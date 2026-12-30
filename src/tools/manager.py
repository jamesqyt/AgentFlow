"""发现已授权的 MCP 工具，绑定仓库快照并整理模型反馈。"""

import asyncio
import json
from time import perf_counter

import httpx
from anyio import BrokenResourceError, ClosedResourceError, EndOfStream
from langchain_core.messages import ToolMessage
from mcp import ClientSession
from mcp.shared.exceptions import McpError

from src.tools.schemas import ToolContext, ToolExecutionResult

# 远程工具即使通过发现接口返回，也必须在本地白名单内。
CODE_TOOLS = {"list_files", "read_file", "search_code", "find_definition", "find_references"}
ALLOWED = CODE_TOOLS | {"search_docs"}
WEB_TOOLS = {"web_search"}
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
    elif data.get("source_type") == "untrusted_web":
        # 网页只供当前模型参考，不能把外部链接当作固定提交的源码位置。
        hits = data["results"]
        fields = ("title", "url", "snippet")
        if not isinstance(hits, list) or not all(
            isinstance(hit, dict) and all(isinstance(hit.get(k), str) for k in fields)
            for hit in hits
        ):
            raise ValueError("网页搜索结果格式错误")
        feedback["results"] = [{k: hit[k] for k in fields} for hit in hits]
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

    # 后续阶段按文件与实际行区间比对证据，不能接受缺失行号或倒置的区间。
    for source in sources:
        start, end = source["start_line"], source["end_line"]
        if not isinstance(source["path"], str) or not source["path"].strip():
            raise ValueError("原文缺少路径")
        if type(start) is not int or type(end) is not int or not 1 <= start <= end:
            raise ValueError("原文行号无效")
    if result.status == "partial":
        feedback.update(truncated=result.truncated, skipped=len(data.get("skipped", [])))

    # 工具的返回结果分为三类
    kind = "feedback"   # 执行反馈：工具失败、没有搜索到结果
    if feedback.get("content") or feedback.get("context", "").strip():
        kind = "source"     # 已读取的原文：读取源码正文、获得 RAG 检索正文
    elif feedback.get("results"):
        kind = "reference"      # 参考结果
    elif feedback.get("matches") or feedback.get("files"):
        kind = "location"   # 调查线索：找到文件、函数定义、引用位置
    feedback["kind"] = kind

    # 错误和未执行的调用可能含有未授权字段，只记录错误提示。
    args = {} if result.status == "error" else call["args"]
    return ToolMessage(
        name=result.tool_name,
        tool_call_id=call["id"],
        status="error" if result.status == "error" else "success",
        content=json.dumps(feedback, ensure_ascii=False, separators=(",", ":")),    # 留给大模型的工具反馈
        artifact={      # 留给程序使用的附加数据。
            "args": args,
            "status": result.status,
            "sources": sources,
            "kind": kind,
            "error_code": result.error_code,
            "error_message": result.error_message,
            "attempts": result.attempts,
            "latency_ms": result.latency_ms,
            "has_data": kind != "feedback",
        },
    )


class ToolManager:
    def __init__(
        self, session: ClientSession, context: ToolContext, *, allow_web: bool = False, code_only: bool = False
    ):
        self.session = session
        self.context = context  # 当前绑定的仓库版本
        # 续查材料只允许在固定快照中查证，防止搜索词外发给网页、向量或重排服务。
        self.allowed = ALLOWED | WEB_TOOLS if allow_web else ALLOWED
        if code_only:
            self.allowed = CODE_TOOLS
        self.schemas = {}  # 提供给模型的工具描述
        self.scopes = {}  # 仅由程序注入的参数

    async def discover(self) -> list[dict]:
        """返回可直接传给 llm.bind_tools() 的列表，隐藏由应用提供的仓库参数。"""
        context = self.context.model_dump(mode="json")
        schemas, scopes = {}, {}
        cursor = None
        while True:
            page = await self.session.list_tools(cursor=cursor)
            for tool in page.tools:
                if tool.name not in self.allowed:
                    continue

                params = tool.model_copy(deep=True).inputSchema
                # 隐藏前记住工具声明的上下文字段。仓库工具必须完整绑定，外部工具不能接收快照。
                scope = {k: v for k, v in context.items() if k in params["properties"]}
                if (tool.name in ALLOWED and scope != context) or (tool.name in WEB_TOOLS and scope):
                    continue
                scopes[tool.name] = scope
                for key in scope:
                    del params["properties"][key]
                    if key in params.get("required", []):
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

        self.schemas, self.scopes = schemas, scopes
        return [{"type": "function", "function": schema} for schema in schemas.values()]

    async def _call(self, name: str, arguments: dict) -> ToolExecutionResult:
        scope = self.scopes[name]
        response = await self.session.call_tool(name, arguments={**arguments, **scope})
        # 结构性验证
        if not response.structuredContent:
            return ToolExecutionResult.failure(name, "MCP_ERROR", "请检查工具参数或服务状态")

        result = ToolExecutionResult.model_validate(response.structuredContent)
        # 检查工具名称与执行状态
        if result.tool_name != name or bool(response.isError) != (result.status == "error"):
            return ToolExecutionResult.failure(name, "INVALID_RESPONSE", "工具返回状态不匹配")
        # 外部参考不能冒充带路径和行号的仓库证据。
        if (
            not scope
            and result.status not in ("error", "empty")
            and (result.data or {}).get("source_type") != "untrusted_web"
        ):
            return ToolExecutionResult.failure(name, "INVALID_RESPONSE", "缺少外部来源标记")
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
            # 先按工具声明检查范围，让模型拿到可修正的提示，避免 MCP 只返回协议错误。
            if isinstance(value, str):
                size, low, high = len(value.strip()), field.get("minLength"), field.get("maxLength")
            elif type(value) is int:
                size, low, high = value, field.get("minimum"), field.get("maximum")
            else:
                continue
            if (low is not None and size < low) or (high is not None and size > high):
                hint = f"{key} 超出范围，请核对工具参数限制"
                return ToolExecutionResult.failure(name, "INVALID_ARGUMENT", hint, attempts=0)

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
