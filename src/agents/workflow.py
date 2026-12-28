"""API 后台任务和命令行共用的仓库调查流程。"""

from time import perf_counter

import httpx
from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, ToolCallLimitMiddleware

from src.agents.research_agent import (
    REPOSITORY_PROMPT,
    TOOL_LIMIT,
    execute_tool,
    investigation_result,
    select_action,
)
from src.shared.llm_provider import get_llm
from src.tools.manager import ToolManager
from src.tools.mcp_client import repository_client
from src.tools.schemas import ToolContext


def create_workflow(tools: list[dict], http: httpx.AsyncClient):
    """直接使用 create_agent 构建的 LangGraph，模型根据每轮反馈选择下一步。"""
    return create_agent(
        model=get_llm(temperature=0, timeout=90, max_retries=0, http_async_client=http),
        tools=tools,
        context_schema=ToolManager,
        system_prompt=REPOSITORY_PROMPT,
        middleware=[
            select_action,
            execute_tool,
            ToolCallLimitMiddleware(run_limit=TOOL_LIMIT),
            ModelCallLimitMiddleware(run_limit=TOOL_LIMIT + 1),
        ],
    )


async def run_workflow(prompt: str, context: ToolContext) -> dict:
    """一次调查绑定一个快照，只发现一次工具，正常结束或异常退出均关闭连接。"""
    if not prompt.strip():
        raise ValueError("请提供调查问题")
    started = perf_counter()
    # Worker 每次 asyncio.run 都会关闭事件循环。模型连接仅在本次调查内复用，
    # 避免下一条任务从 SDK 缓存取出绑定旧循环的 HTTP 连接。
    async with repository_client() as session, httpx.AsyncClient(timeout=90) as http:
        manager = ToolManager(session, context)
        tools = await manager.discover()
        if not tools:
            raise RuntimeError("当前没有可用的仓库工具")
        workflow = create_workflow(tools, http)
        result = await workflow.ainvoke(
            {"messages": [{"role": "user", "content": prompt}]}, context=manager
        )
    report = investigation_result(result["messages"])
    report["usage"]["duration_ms"] = round((perf_counter() - started) * 1000)
    return report
