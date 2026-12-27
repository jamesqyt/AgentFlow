"""离线测试工具管理器；指定环境变量后增加真实 Docker 协议测试。"""

import asyncio
import os
import unittest
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import httpx
from langchain_openai import ChatOpenAI

from src.mcp_server.server import mcp, search_docs
from src.repository.git_provider import SourceNotFound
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
        self.assertEqual(len(bound.kwargs["tools"]), 6)
        params = self.manager.schemas["search_docs"]["parameters"]
        self.assertEqual(set(params["properties"]), {"query"})
        self.assertEqual(params["required"], ["query"])
        for tool in self.tools:
            params = tool["function"]["parameters"]
            self.assertFalse({"repository_id", "commit_sha"} & params["properties"].keys())
        self.assertNotIn("web_search", self.manager.schemas)

    async def test_docs_arguments(self):
        for key in ("repository_id", "commit_sha", "mode", "top_k", "max_tokens"):
            result = await self.manager.execute("search_docs", {"query": "审批", key: "x"})
            self.assertEqual(result.error_code, "INVALID_ARGUMENT")
        self.session.call_tool.assert_not_called()

    async def test_docs_result(self):
        # 只替换数据库查询和检索本身，验证参数注入及 MCP 封装前后的状态和数据。
        scope = self.context.model_dump(mode="json")

        async def call_tool(name, arguments):
            self.assertEqual(name, "search_docs")
            self.assertEqual(arguments, {**scope, "query": "审批"})
            return await search_docs(**arguments)

        self.session.call_tool.side_effect = call_tool
        data = {**scope, "context": "", "matches": [], "skipped": []}
        cases = [
            ToolExecutionResult.from_data("search_docs", data),
            ToolExecutionResult.from_data("search_docs", {**data, "skipped": ["VECTOR_TIMEOUT"]}),
            ToolExecutionResult.failure("search_docs", "INDEX_NOT_READY", "未建立索引"),
        ]
        with (
            patch("src.mcp_server.server.get_repository_url") as lookup,
            patch("src.rag.retriever.DocumentRetriever") as retriever,
        ):
            for expected in cases:
                retriever.return_value.search.return_value = expected
                result = await self.manager.execute("search_docs", {"query": "审批"})
                lookup.assert_called_with(self.context)
                retriever.assert_called_with(self.context)
                retriever.return_value.search.assert_called_with("审批")
                self.assertEqual(result.status, expected.status)
                self.assertEqual(result.data, expected.data)
                self.assertEqual(result.error_code, expected.error_code)
                self.assertEqual(result.attempts, 1)

    async def test_docs_missing_snapshot(self):
        with (
            patch("src.mcp_server.server.get_repository_url", side_effect=SourceNotFound),
            patch("src.rag.retriever.DocumentRetriever") as retriever,
        ):
            result = await search_docs(**self.context.model_dump(), query="审批")
            self.assertTrue(result.isError)
            self.assertEqual(result.structuredContent["error_code"], "NOT_FOUND")
            retriever.assert_not_called()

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
    @unittest.skipUnless(os.getenv("MCP_TEST_DOCS_SHA"), "需要已建索引的上游快照和外部模型")
    async def test_live_docs(self):
        context = ToolContext(
            repository_id=os.environ["MCP_TEST_REPO"], commit_sha=os.environ["MCP_TEST_DOCS_SHA"]
        )
        async with repository_client() as session:
            manager = ToolManager(session, context)
            await manager.discover()
            result = await manager.execute("search_docs", {"query": "任务暂停之后如何进行人工审批？"})
            self.assertEqual(result.status, "success", result.error_code)
            self.assertIn("/approve", result.data["context"])
            self.assertLessEqual(result.data["token_count"], 1200)
            self.assertLessEqual(len(result.data["matches"]), 3)
            # 只有压缩后实际展示的行号可用于回查审批示例。
            locations = [
                loc for hit in result.data["matches"] if hit["source_type"] == "documentation"
                for loc in hit["selected_ranges"]
                if loc["path"] == "README.md" and loc["start_line"] <= 74 and loc["end_line"] >= 76
            ]
            self.assertTrue(locations)
            args = {key: locations[0][key] for key in ("path", "start_line", "end_line")}
            original = await manager.execute("read_file", args)
            self.assertEqual(original.status, "success")
            self.assertEqual(original.data["url"], locations[0]["url"])
            self.assertIn(context.commit_sha, original.data["url"])
            self.assertIn("/approve", original.data["content"])
            empty = await manager.execute("search_docs", {"query": "如何配置支付宝支付回调？"})
            self.assertEqual(empty.status, "empty")
            self.assertFalse(empty.data["matches"])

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
