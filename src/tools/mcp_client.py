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
    # 依次建立 HTTP 连接、MCP 消息流和协议会话。调用方退出时按相反顺序释放。
    async with (
        httpx.AsyncClient(
            headers={"Authorization": f"Bearer {token}"}, timeout=30, trust_env=False,
            follow_redirects=False,
        ) as http,
        streamable_http_client(url, http_client=http) as (reader, writer, _),
        ClientSession(reader, writer) as session,
    ):
        await asyncio.wait_for(session.initialize(), timeout=15)
        yield session
