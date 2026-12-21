"""把远程源码工具和本地搜索工具转换成 LangChain 能识别的描述。"""

import asyncio
import json
from time import perf_counter

import httpx
from anyio import BrokenResourceError, ClosedResourceError, EndOfStream
from langchain_core.utils.function_calling import convert_to_openai_tool
from mcp import ClientSession
from mcp.shared.exceptions import McpError

from src.tools.schemas import ToolContext, ToolExecutionResult

# 远程工具即使通过发现接口返回，也必须在本地白名单内。
ALLOWED = {"list_files", "read_file", "search_code", "find_definition", "find_references"}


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
       
        # 合格性校验
        if name not in self.schemas:
            return ToolExecutionResult.failure(name, "ACCESS_DENIED", "工具未启用或尚未发现")
        params = self.schemas[name]["parameters"]
        if (not isinstance(arguments, dict)     # 参数是否为字典
                or set(arguments) - params["properties"].keys() # 判断是否包含额外参数
                or not set(params.get("required", [])).issubset(arguments)  # 是否缺少必填参数
                ):
            return ToolExecutionResult.failure(name, "INVALID_ARGUMENT", "参数缺失或包含未授权字段")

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
                result = ToolExecutionResult.failure(name, "INVALID_ARGUMENT", "工具参数或结果格式错误")
            
            if not result.retryable or attempt == 2:
                break
            await asyncio.sleep(0.2)

        result.attempts = attempt
        result.latency_ms = round((perf_counter() - started) * 1000, 2)
        return result
