"""离线测试工具管理器；指定环境变量后增加真实 Docker 协议测试。"""

import asyncio
import os
import unittest
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import httpx
from langchain_openai import ChatOpenAI

from src.mcp_server.server import mcp
from src.tools.manager import ALLOWED, ToolManager
from src.tools.mcp_client import DEFAULT_URL, repository_client
from src.tools.schemas import ToolContext, ToolExecutionResult

SHA = "4842c3478033543b68873f68f5e5205f50eba755"


class ToolManagerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.session = AsyncMock()
        self.session.list_tools.return_value.tools = await mcp.list_tools()
        self.session.list_tools.return_value.nextCursor = None
        self.context = ToolContext(repository_id=uuid4(), commit_sha=SHA)
        self.manager = ToolManager(self.session, self.context)
        self.tools = await self.manager.discover()

    async def test_model_schema(self):
        # 仅验证 LangChain 绑定，无需真实模型或 API Key。
        bound = ChatOpenAI(model="demo", api_key="unused").bind_tools(self.tools)
        self.assertEqual(len(bound.kwargs["tools"]), 5)
        for tool in self.tools:
            params = tool["function"]["parameters"]
            self.assertFalse({"repository_id", "commit_sha"} & params["properties"].keys())
        self.assertNotIn("web_search", self.manager.schemas)

    async def test_deny_overrides(self):
        for args in ({"commit_sha": "a" * 40}, {"repository_id": str(uuid4())}, {"extra": 1}):
            result = await self.manager.execute("list_files", args)
            self.assertEqual(result.error_code, "INVALID_ARGUMENT")
        result = await self.manager.execute("web_search", {"query": "demo"})
        self.assertEqual(result.error_code, "ACCESS_DENIED")
        self.session.call_tool.assert_not_called()

    async def test_retry(self):
        self.session.call_tool.side_effect = TimeoutError()
        result = await self.manager.execute("list_files", {})
        self.assertEqual(result.error_code, "TIMEOUT")
        self.assertEqual(result.attempts, 2)
        self.assertEqual(self.session.call_tool.call_count, 2)

    async def test_wrong_snapshot(self):
        response = self.session.call_tool.return_value
        response.isError = False
        response.structuredContent = {"tool_name": "list_files", "status": "success",
                                      "data": {"commit_sha": "a" * 40}}
        result = await self.manager.execute("list_files", {})
        self.assertEqual(result.error_code, "SCOPE_MISMATCH")
        self.assertIsNone(result.data)

    async def test_local_web_is_opt_in(self):
        manager = ToolManager(self.session, self.context, allow_web=True)
        await manager.discover()
        with patch("src.agents.web_search._fetch", return_value=[{"url": "https://example.org"}]), \
                patch.dict(os.environ, TAVILY_API_KEY="fake"):
            result = await manager.execute("web_search", {"query": "Python"})
        self.assertEqual(result.status, "success")
        self.session.call_tool.assert_not_called()

    def test_partial(self):
        result = ToolExecutionResult.from_data("search_code", {"matches": [], "skipped": ["x.py"]})
        self.assertEqual(result.status, "partial")


@unittest.skipUnless(os.getenv("MCP_TEST_REPO"), "需要已导入的 AgentFlow 原版快照")
class ProtocolTests(unittest.IsolatedAsyncioTestCase):
    async def test_live(self):
        async with httpx.AsyncClient() as http:
            self.assertEqual((await http.post(DEFAULT_URL)).status_code, 401)
        context = ToolContext(repository_id=os.environ["MCP_TEST_REPO"], commit_sha=SHA)
        other = context.model_copy(update={"commit_sha": "0" * 40})
        async with repository_client() as session:
            a, b = ToolManager(session, context), ToolManager(session, other)
            await asyncio.gather(a.discover(), b.discover())
            self.assertEqual(set(a.schemas), ALLOWED)
            good, missing = await asyncio.gather(
                a.execute("find_definition", {"symbol": "search_general"}),
                b.execute("list_files", {}),
            )
            self.assertEqual(good.data["matches"][0]["start_line"], 47)
            self.assertEqual(missing.error_code, "NOT_FOUND")
            cases = [
                ("read_file", {"path": ".env"}, "error", "ACCESS_DENIED"),
                ("read_file", {"path": "README.md", "start_line": 0}, "error", "INVALID_ARGUMENT"),
                ("search_code", {"query": "definitely_absent_1234"}, "empty", None),
                ("search_code", {"query": "MemorySaver", "limit": 1}, "partial", None),
            ]
            for name, args, status, code in cases:
                result = await a.execute(name, args)
                self.assertEqual((result.status, result.error_code), (status, code))
                self.assertEqual(result.attempts, 1)
