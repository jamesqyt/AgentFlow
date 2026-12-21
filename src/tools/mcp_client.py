"""每次调查复用一个官方 MCP ClientSession，结束或暂停时自动释放。"""

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

DEFAULT_URL = "http://repository-mcp:8001/mcp"


@asynccontextmanager
async def repository_client(url: str = DEFAULT_URL, token: str | None = None):
    """服务地址和凭证只能由应用指定，不能从模型的工具参数中读取。"""
    if token is None:
        token = Path("/run/agentflow/token").read_text().strip()
    async with httpx.AsyncClient(   # 负责 HTTP 网络请求
        headers={"Authorization": f"Bearer {token}"}, timeout=30, trust_env=False,
        follow_redirects=False,     # 不自动跟随 HTTP 重定向。
    ) as http:
        async with streamable_http_client(url, http_client=http) as (reader, writer, _):    # 负责 MCP 消息传输
            async with ClientSession(reader, writer) as session:    # 负责 MCP 协议操作
                await asyncio.wait_for(session.initialize(), timeout=15)
                yield session   # yield是把数据交给外部（with代码块）使用，同时保留原始执行位置，（等待with代码块执行完）恢复后续执行
