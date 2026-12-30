"""离线测试工具管理器；指定环境变量后增加真实 Docker 协议测试。"""

import asyncio
import json
import os
import unittest
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import httpx
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_openai import ChatOpenAI
from mcp.shared.memory import create_connected_server_and_client_session

from src.mcp_server.server import execute, mcp, search_docs
from src.repository.git_provider import SourceNotFound
from src.tools.manager import ALLOWED, ToolManager, tool_message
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

    async def test_continuation_is_code_only(self):
        # 即使部署允许联网，续查也不能通过直接调用绕过工具清单。
        manager = ToolManager(self.session, self.context, allow_web=True, code_only=True)
        await manager.discover()
        self.assertEqual(set(manager.schemas), ALLOWED - {"search_docs"})
        for name in ("search_docs", "web_search"):
            result = await manager.execute(name, {"query": "日志片段"})
            self.assertEqual((result.error_code, result.attempts), ("ACCESS_DENIED", 0))
        self.session.call_tool.assert_not_called()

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
        self.assertEqual(result.attempts, 0)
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

    async def test_web_reference_through_mcp(self):
        from src.agents.research_agent import investigation_result

        # 使用官方 SDK 跑通发现、远程调用和反馈转换，只替换搜索服务商的网络请求。
        args = {"query": "Python pathlib", "max_results": 2}
        hit = {"url": "https://example.org", "title": "pathlib", "snippet": "公开参考"}
        async with create_connected_server_and_client_session(mcp) as session:
            manager = ToolManager(session, self.context, allow_web=True)
            self.assertEqual(len(await manager.discover()), 7)
            params = manager.schemas["web_search"]["parameters"]
            self.assertEqual(set(params["properties"]), set(args))
            with (
                patch.dict(os.environ, TAVILY_API_KEY="fake"),
                patch("src.mcp_server.web_search._fetch", return_value=[hit]),
                patch.object(session, "call_tool", wraps=session.call_tool) as send,
            ):
                result = await manager.execute("web_search", args)
                send.assert_awaited_once_with("web_search", arguments=args)
        self.assertEqual(result.status, "success")
        msg = tool_message({"id": "w", "args": args}, result)
        self.assertEqual(json.loads(msg.content)["results"], [hit])
        self.assertEqual(msg.artifact["kind"], "reference")
        record = investigation_result([msg], "research", 6)
        self.assertEqual(record["usage"]["tool_executions"], 1)
        self.assertEqual(record["sources"], [])
        self.assertEqual(record["evidence"], [])

    async def test_reject_web_overrides_and_invalid_results(self):
        manager = ToolManager(self.session, self.context, allow_web=True)
        await manager.discover()
        for extra in ({"commit_sha": SHA}, {"repository_id": "other"}, {"backend": "serpapi"},
                      {"max_results": 11}, {"query": "   "}, {"query": "a" * 401}):
            result = await manager.execute("web_search", {"query": "public", **extra})
            self.assertEqual(result.error_code, "INVALID_ARGUMENT")
        self.session.call_tool.assert_not_called()
        response = self.session.call_tool.return_value
        response.isError = False
        response.structuredContent = ToolExecutionResult.from_data(
            "web_search", {"matches": [{"path": "fake.py"}]}
        ).model_dump()
        result = await manager.execute("web_search", {"query": "public"})
        self.assertEqual(result.error_code, "INVALID_RESPONSE")

    async def test_reject_inconsistent_scope_declarations(self):
        # 错误 Schema 既不能绕开仓库版本校验，也不能让网页工具带走仓库参数。
        page = self.session.list_tools.return_value
        page.tools = [t.model_copy(deep=True) for t in page.tools]
        tools = {t.name: t for t in page.tools}
        del tools["read_file"].inputSchema["properties"]["commit_sha"]
        tools["web_search"].inputSchema["properties"]["repository_id"] = {"type": "string"}
        manager = ToolManager(self.session, self.context, allow_web=True)
        await manager.discover()
        self.assertNotIn("read_file", manager.schemas)
        self.assertNotIn("web_search", manager.schemas)

    def test_partial(self):
        result = ToolExecutionResult.from_data("search_code", {"matches": [], "skipped": ["x.py"]})
        self.assertEqual(result.status, "partial")
        msg = tool_message({"id": "1", "args": {}}, result)
        self.assertEqual(json.loads(msg.content)["skipped"], 1)
        self.assertFalse(msg.artifact["has_data"])
        self.assertEqual(msg.artifact["kind"], "feedback")

    async def test_schema_type_errors_are_actionable(self):
        for key, value in [("start_line", "first"), ("end_line", False), ("path", 12)]:
            with self.subTest(key=key):
                result = await self.manager.execute("read_file", {"path": "a.py", key: value})
                self.assertEqual(result.error_code, "INVALID_ARGUMENT")
                self.assertIn(key, result.error_message)
                self.assertEqual(result.attempts, 0)
        self.session.call_tool.assert_not_called()

    def test_argument_feedback(self):
        with patch("src.mcp_server.server.get_repository_url", return_value="https://github.com/a/b"):
            for name, args, hint in [
                ("find_definition", {"symbol": "run()"}, "括号"),
                ("find_references", {"symbol": "a.run"}, "symbol"),
                ("read_file", {"path": "a.py", "start_line": 0}, "start_line"),
                ("read_file", {"path": "a.py", "start_line": 2, "end_line": 1}, "end_line"),
            ]:
                result = execute(name, **self.context.model_dump(), **args)
                self.assertEqual(result.error_code, "INVALID_ARGUMENT")
                self.assertIn(hint, result.error_message)

    def test_document_observation(self):
        # 两次检索都出现 D1，程序按调用 ID 区分，模型不接收整段原文和评分。
        for key in ("a", "b"):
            location = {"path": key + ".md", "start_line": 3, "end_line": 5, "url": "原文链接"}
            result = ToolExecutionResult.from_data("search_docs", {
                "context": "[D1] 审批接口",
                "matches": [{"label": "D1", "content": "冗余正文", "selected_ranges": [location]}],
            })
            msg = tool_message({"id": key, "args": {"query": "审批"}}, result)
            self.assertEqual(msg.tool_call_id, key)
            self.assertIn(key + ".md:3-5", msg.content)
            self.assertNotIn("冗余正文", msg.content)
            self.assertNotIn("原文链接", msg.content)
            self.assertEqual(msg.artifact["sources"], [{"label": "D1", **location}])

    async def test_agent_correction(self):
        from src.agents.workflow import run_research

        # 只替换模型响应和网络。真实 Agent 必须把错误传回下一轮，并沿用快照。
        def reply(message):
            return ChatResult(generations=[ChatGeneration(message=message)])

        calls = [
            {"id": "bad", "name": "read_file", "args": {}},
            {"id": "fixed", "name": "read_file", "args": {"path": "a.py"}},
        ]
        model = ChatOpenAI(model="demo", api_key="unused")
        scope = self.context.model_dump(mode="json")
        self.session.call_tool.return_value.isError = False
        self.session.call_tool.return_value.structuredContent = ToolExecutionResult.from_data(
            "read_file", {**scope, "path": "a.py", "content": "x = 1", "url": "原文链接",
                          "start_line": 1, "end_line": 1, "next_line": 2, "total_lines": 2},
        ).model_dump()
        replies = [reply(AIMessage(content="", tool_calls=[call])) for call in calls]
        replies.append(reply(AIMessage(content="x 的值为 1")))
        with (
            patch("src.agents.workflow.get_llm", return_value=model),
            patch("src.agents.workflow.repository_client") as client,
            patch.object(ChatOpenAI, "_agenerate", side_effect=replies) as generate,
        ):
            client.return_value.__aenter__.return_value = self.session
            result = await run_research("检查 x", self.context)
        error = generate.call_args_list[1].args[0][-1]
        self.assertEqual((error.tool_call_id, error.status), ("bad", "error"))
        self.assertIn("path", error.content)
        self.assertFalse(error.artifact["sources"])
        self.session.call_tool.assert_awaited_once_with("read_file", arguments={"path": "a.py", **scope})
        self.assertEqual(result["answer"], "x 的值为 1")
        usage = result["usage"]
        self.assertEqual((usage["model_calls"], usage["tool_requests"]), (3, 2))
        self.assertEqual((usage["tool_executions"], usage["tool_attempts"]), (1, 1))
        for field in ("input_tokens", "output_tokens", "total_tokens"):
            self.assertIsNone(usage[field])
        actual = json.loads(generate.call_args_list[2].args[0][-1].content)
        self.assertEqual((actual["end_line"], actual["next_line"]), (1, 2))
        self.assertEqual(actual["content"], "1|x = 1")
        self.assertNotIn("commit_sha", actual)

    async def test_agent_stops_without_evidence(self):
        from src.agents.workflow import run_research

        # 每轮换文件，避免重复拦截先于预算生效。收尾时模型即使继续请求也不能执行。
        model = ChatOpenAI(model="demo", api_key="unused")
        for code, limit in [("ACCESS_DENIED", 1), ("SCOPE_MISMATCH", 1), ("INVALID_ARGUMENT", 6)]:
            error = ToolExecutionResult.failure("read_file", code, "测试错误")
            replies = []
            for n in range(limit + 1):
                call = {"id": str(n), "name": "read_file", "args": {"path": f"file{n}.py"}}
                message = AIMessage(content="", tool_calls=[call])
                replies.append(ChatResult(generations=[ChatGeneration(message=message)]))
            with (
                self.subTest(code=code),
                patch("src.agents.workflow.get_llm", return_value=model),
                patch("src.agents.workflow.repository_client") as client,
                patch.object(ChatOpenAI, "_agenerate", side_effect=replies) as generate,
                patch.object(ToolManager, "execute", return_value=error) as dispatch,
            ):
                client.return_value.__aenter__.return_value = self.session
                result = await run_research("检查配置", self.context)
                # 权限和快照错误立即退出。只有耗尽工具额度时需要调用模型收尾。
                self.assertEqual(generate.await_count, limit + int(code == "INVALID_ARGUMENT"))
                self.assertEqual(dispatch.await_count, limit)
                if code == "INVALID_ARGUMENT":
                    self.assertNotIn("tools", generate.call_args.kwargs)
                self.assertIn("无法确认", result["answer"])
                expected = "BUDGET_EXHAUSTED" if code == "INVALID_ARGUMENT" else code
                self.assertEqual(result["stop_reason"], expected)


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
