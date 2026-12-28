"""把远程源码工具和本地搜索工具转换成 LangChain 能识别的描述。"""

import asyncio
import json
from time import perf_counter

import httpx
from anyio import BrokenResourceError, ClosedResourceError, EndOfStream
from langchain_core.messages import ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool
from mcp import ClientSession
from mcp.shared.exceptions import McpError

from src.tools.schemas import ToolContext, ToolExecutionResult

# 远程工具即使通过发现接口返回，也必须在本地白名单内。
ALLOWED = {"list_files", "read_file", "search_code", "find_definition", "find_references", "search_docs"}
LOCATION_FIELDS = ("path", "start_line", "end_line", "url")


def tool_message(call: dict, result: ToolExecutionResult) -> ToolMessage:
    """模型只看决策所需的内容，原文位置和运行统计留给程序。"""
    data = result.data or {}
    feedback = {"status": result.status}
    sources = []
    if result.status == "error":
        feedback.update(code=result.error_code, message=result.error_message)
    elif result.status == "empty":
        feedback["message"] = "本次未命中"
    elif result.tool_name == "search_docs":
        # 每次检索都从 D1 编号，用本条消息的 tool_call_id 区分不同轮次的同名引用。
        feedback["context"] = data.get("context", "")
        for hit in data["matches"]:
            for location in hit["selected_ranges"]:
                sources.append({"label": hit["label"], **{k: location[k] for k in LOCATION_FIELDS}})
        feedback["locations"] = [
            f"{s['label']} {s['path']}:{s['start_line']}-{s['end_line']}" for s in sources
        ]
        if feedback["context"].strip() and not sources:
            raise ValueError("文档正文缺少原文位置")
    elif result.tool_name == "read_file":
        # 成功读完请求范围不代表读完了目标函数，保留实际行号供模型判断。
        fields = ("path", "start_line", "end_line", "total_lines", "next_line")
        feedback.update({key: data[key] for key in fields})
        feedback["content"] = ""
        if data["content"].strip():
            # 只给模型看到的文本加行号，引用仍指向未改动的 Git 原文。
            feedback["content"] = "\n".join(
                f"{line}|{text}" for line, text in enumerate(data["content"].split("\n"), data["start_line"])
            )
            sources.append({key: data[key] for key in LOCATION_FIELDS})
    elif result.tool_name == "list_files":
        feedback.update({key: data[key] for key in ("files", "total", "next_offset")})
        if not isinstance(data["files"], list) or not all(isinstance(path, str) for path in data["files"]):
            raise ValueError("目录格式错误")
    else:
        # 定义、引用和文本搜索都只返回候选位置与单行预览。
        fields = ("path", "start_line", "end_line", "kind", "preview", "preview_truncated")
        feedback["matches"] = [{k: hit[k] for k in fields if k in hit} for hit in data["matches"]]
        sources = [
            {key: hit[key] for key in (*LOCATION_FIELDS, "kind")}
            for hit in data["matches"]
        ]

    if result.status == "partial":
        feedback.update(truncated=result.truncated, skipped=len(data.get("skipped", [])))
    # 目录和命中预览只负责定位。空文件、零命中的 partial 也没有可用正文。
    kind = "feedback"
    if feedback.get("content") or feedback.get("context", "").strip():
        kind = "source"
    elif feedback.get("matches") or feedback.get("files"):
        kind = "location"
    feedback["kind"] = kind
    # 错误和未执行的调用可能含有未授权字段，只记录错误提示。
    args = {} if result.status == "error" else call["args"]
    return ToolMessage(
        name=result.tool_name,
        tool_call_id=call["id"],
        status="error" if result.status == "error" else "success",
        content=json.dumps(feedback, ensure_ascii=False, separators=(",", ":")),
        artifact={
            "args": args, "status": result.status, "sources": sources, "kind": kind,
            "error_code": result.error_code, "error_message": result.error_message,
            "attempts": result.attempts, "latency_ms": result.latency_ms,
            "has_data": kind != "feedback",
        },
    )


class ToolManager:
    def __init__(self, session: ClientSession,
                 context: ToolContext, *, allow_web: bool = False):
        self.session = session
        self.context = context  # 当前绑定的仓库版本
        self.allow_web = allow_web
        self.schemas = {}   # 当前允许使用的工具描述

    async def discover(self) -> list[dict]:
        """返回可直接传给 llm.bind_tools() 的列表，隐藏由应用提供的仓库参数。"""
        schemas = {}
        cursor = None
        while True:
            # 分页获取工具的方法，得到的是该页所有工具
            page = await self.session.list_tools(cursor=cursor)
            for tool in page.tools:
                if tool.name not in ALLOWED:
                    continue

                params = tool.model_copy(deep=True).inputSchema     # 深拷贝，防止修改源数据
                for key in self.context.model_dump():
                    # 删除一些必填参数字段，不让模型继续提供（隐藏仓库参数）
                    params["properties"].pop(key, None)
                    if key in params.get("required", []):   # 两个位置都删除
                        params["required"].remove(key)

                params["additionalProperties"] = False  # 禁止额外参数
                schemas[tool.name] = {
                    "name": tool.name,
                    "description": tool.description or "",
                    "parameters": params,
                }
            cursor = page.nextCursor
            if not cursor:
                break

        if self.allow_web:
            from src.agents.web_search import web_search
            schemas["web_search"] = convert_to_openai_tool(web_search)["function"]

        # 最终的工具描述
        self.schemas = schemas
        # 转化为OpenAI 风格的工具描述，符合模型条件
        return [{"type": "function", "function": schema} for schema in schemas.values()]

    async def _call(self, name: str, arguments: dict) -> ToolExecutionResult:
        # 本地工具调用
        if name == "web_search":
            from src.agents.web_search import SearchError, web_search
            try:
                content = await web_search.ainvoke(arguments)   # 使用LangChain 异步调用接口
            except SearchError as exc:
                return ToolExecutionResult.failure(name, "WEB_SEARCH_FAILED", str(exc))
            return ToolExecutionResult.from_data(name, json.loads(content))

        # 远程工具调用
        scope = self.context.model_dump(mode="json")    # 工具上下文变为json格式
        response = await self.session.call_tool(name, arguments={**arguments, **scope})    # 这里会注入仓库ID和commit
        # 结构性验证
        if not response.structuredContent:
            return ToolExecutionResult.failure(name, "MCP_ERROR", "请检查工具参数或服务状态")

        result = ToolExecutionResult.model_validate(response.structuredContent)
        # 检查工具名称与执行状态
        if result.tool_name != name or bool(response.isError) != (result.status == "error"):
            return ToolExecutionResult.failure(name, "INVALID_RESPONSE", "工具返回状态不匹配")
        # 检查返回结果所属仓库版本
        if result.status != "error" and any(
            (result.data or {}).get(k) != v for k, v in scope.items()
        ):
            return ToolExecutionResult.failure(name, "SCOPE_MISMATCH", "返回数据不属于当前快照")

        return result

    async def execute(self, name: str, arguments: dict) -> ToolExecutionResult:
        """只对临时故障额外尝试一次。参数错误交给调用方修正。"""
        started = perf_counter()    # 用于精确计算经过的时间

        # 本地拒绝计入模型的调用预算，但没有真正发出请求。
        if name not in self.schemas:
            return ToolExecutionResult.failure(name, "ACCESS_DENIED", "工具未启用或尚未发现", attempts=0)
        params = self.schemas[name]["parameters"]
        if not isinstance(arguments, dict) or set(arguments) - params["properties"].keys():
            return ToolExecutionResult.failure(name, "INVALID_ARGUMENT", "只允许传入工具声明的参数", attempts=0)
        missing = set(params.get("required", [])) - arguments.keys()
        if missing:
            hint = "缺少必填参数 " + ", ".join(sorted(missing))
            return ToolExecutionResult.failure(name, "INVALID_ARGUMENT", hint, attempts=0)

        # 沿用发现时的参数类型，end_line 允许整数或 null。用实际类型区分布尔值和整数。
        types = {str: "string", int: "integer", type(None): "null"}
        for key, value in arguments.items():
            field = params["properties"][key]
            expected = [item["type"] for item in field.get("anyOf", [field]) if "type" in item]
            if expected and types.get(type(value)) not in expected:
                labels = {"string": "字符串", "integer": "整数", "null": "null"}
                hint = " 或 ".join(labels.get(t, t) for t in expected)
                return ToolExecutionResult.failure(name, "INVALID_ARGUMENT", f"{key} 应为{hint}", attempts=0)

        # 允许执行两次
        for attempt in (1, 2):
            try:
                result = await asyncio.wait_for(self._call(name, arguments), timeout=35)

            except (TimeoutError, httpx.TimeoutException):
                result = ToolExecutionResult.failure(name, "TIMEOUT", "工具服务超时", True)
            except (httpx.TransportError, ConnectionError, BrokenResourceError, ClosedResourceError, EndOfStream):
                result = ToolExecutionResult.failure(name, "UNAVAILABLE", "无法连接工具服务", True)
            except McpError:
                result = ToolExecutionResult.failure(name, "MCP_ERROR", "MCP 请求失败")
            except ValueError:
                result = ToolExecutionResult.failure(name, "INVALID_RESPONSE", "工具返回格式错误")

            if not result.retryable or attempt == 2:
                break
            await asyncio.sleep(0.2)

        result.attempts = attempt
        result.latency_ms = round((perf_counter() - started) * 1000, 2)
        return result
