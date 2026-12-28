"""离线验证实际的 LangGraph 工具循环，只代替模型响应和 MCP 传输。"""

import asyncio
import json
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_openai import ChatOpenAI
from mcp.types import CallToolResult

from src.agents.research_agent import TOOL_LIMIT
from src.agents.workflow import run_workflow
from src.mcp_server.server import mcp
from src.tools.manager import ToolManager
from src.tools.schemas import ToolExecutionResult


def test_consecutive_worker_tasks_release_model_connections(snapshot, monkeypatch):
    """模拟同一 Worker 进程连续两次 asyncio.run，保留真实的模型客户端。"""
    monkeypatch.setenv("LLM_API_KEY", "unused")
    monkeypatch.setenv("LLM_BASE_URL", "https://model.invalid/v1")
    monkeypatch.setenv("LLM_MODEL", "demo")
    clients = []

    async def reply(client, request, **kwargs):
        clients.append(client)
        return httpx.Response(
            200,
            request=request,
            json={
                "model": "demo",
                "id": "1",
                "object": "chat.completion",
                "created": 1,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "结束"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", reply)
    with patch("src.agents.workflow.repository_client") as connect:
        client = connect.return_value.__aenter__.return_value
        client.list_tools.return_value.tools = asyncio.run(mcp.list_tools())
        client.list_tools.return_value.nextCursor = None
        for _ in range(2):
            asyncio.run(run_workflow("查询", snapshot))
            assert clients[-1].is_closed
    assert len(clients) == 2 and clients[0] is not clients[1]


@pytest.fixture
async def session():
    client = AsyncMock()
    client.list_tools.return_value.tools = await mcp.list_tools()
    client.list_tools.return_value.nextCursor = None
    with patch("src.agents.workflow.repository_client") as connect:
        connect.return_value.__aenter__.return_value = client
        yield client
        connect.assert_called_once()
        connect.return_value.__aexit__.assert_awaited_once()
        client.list_tools.assert_awaited_once()


@pytest.fixture
def respond(monkeypatch):
    model = ChatOpenAI(model="demo", api_key="unused")
    monkeypatch.setattr("src.agents.workflow.get_llm", lambda **kwargs: model)

    def responses(*turns, answer="没有依据的肯定结论", usage=None):
        messages = [
            AIMessage(content="", tool_calls=calls, usage_metadata=usage) for calls in turns
        ]
        if isinstance(answer, dict):
            answer = json.dumps(answer, ensure_ascii=False)
        messages.append(AIMessage(content=answer, usage_metadata=usage))
        return [ChatResult(generations=[ChatGeneration(message=m)]) for m in messages]

    return responses


def turn(call_id, name, **args):
    return [{"id": call_id, "name": name, "args": args}]


def reply(snapshot, name, **data):
    result = ToolExecutionResult.from_data(name, {**snapshot.model_dump(mode="json"), **data})
    return CallToolResult(content=[], structuredContent=result.model_dump())


def file_reply(snapshot, path, content, line=1, total=1):
    return reply(
        snapshot,
        "read_file",
        path=path,
        content=content,
        start_line=line,
        end_line=line,
        total_lines=total,
        next_line=line + 1 if line < total else None,
        url=f"test/{path}#L{line}",
    )


@pytest.mark.parametrize("scenario", ["complete", "first_miss", "missing_implementation"])
async def test_investigation_evidence(snapshot, session, respond, scenario):
    """固定模型回复，只验证上一轮的真实工具反馈、来源和最终缺口能否传递。"""
    turns, replies = [], []
    if scenario == "first_miss":
        turns.append(turn("miss", "search_code", query="联网检索"))
        replies.append(reply(snapshot, "search_code", matches=[]))
    turns.extend(
        [
            turn("caller", "read_file", path="api.py"),
            turn("callee", "read_file", path="service.py"),
        ]
    )
    replies.append(file_reply(snapshot, "api.py", "def search(q): return service.lookup(q)"))
    missing = scenario == "missing_implementation"
    if missing:
        error = ToolExecutionResult.failure("read_file", "NOT_FOUND", "没有此文件")
        replies.append(
            CallToolResult(isError=True, content=[], structuredContent=error.model_dump())
        )
    else:
        replies.append(file_reply(snapshot, "service.py", "def lookup(q): return 'demo'"))
    session.call_tool.side_effect = replies
    report = {
        "answer": "只确认 search 调用了 lookup。" if missing else "lookup 返回固定字符串。",
        "open_questions": ["lookup 是否联网？"] if missing else [],
        "required_inputs": [],
        "stop_reason": "INSUFFICIENT_EVIDENCE" if missing else "ANSWER_READY",
    }
    usage = {"input_tokens": 9, "output_tokens": 2, "total_tokens": 11}
    with patch.object(
        ChatOpenAI, "_agenerate", side_effect=respond(*turns, answer=report, usage=usage)
    ) as model:
        result = await run_workflow("search 联网了吗？", snapshot)
    shown = [json.loads(call.args[0][-1].content) for call in model.call_args_list[1:]]
    if scenario == "first_miss":
        assert shown[0]["status"] == "empty"
    assert "service.lookup" in shown[-2]["content"]
    assert shown[-1]["kind"] == ("feedback" if missing else "source")
    assert {key: result[key] for key in report} == report
    assert {s["path"] for s in result["sources"]} == (
        {"api.py"} if missing else {"api.py", "service.py"}
    )
    assert result["usage"]["model_calls"] == len(turns) + 1
    for field, tokens in usage.items():
        assert result["usage"][field] == tokens * (len(turns) + 1)
    assert result["usage"]["duration_ms"] >= 0


@pytest.mark.parametrize("answer", ["没有依据的肯定结论", ""])
async def test_request_missing_user_info(snapshot, session, respond, answer):
    report = {
        "answer": answer,
        "open_questions": ["哪一次请求失败？"],
        "required_inputs": ["请提供脱敏的请求标识和时间。"],
        "stop_reason": "NEEDS_USER_INPUT",
    }
    with patch.object(ChatOpenAI, "_agenerate", side_effect=respond(answer=report)):
        result = await run_workflow("昨天那次为什么失败？", snapshot)
    session.call_tool.assert_not_called()
    assert result["stop_reason"] == "NEEDS_USER_INPUT"
    assert result["open_questions"] == report["open_questions"]
    assert result["required_inputs"] == report["required_inputs"]
    assert not result["sources"]
    assert "无法确认" in result["answer"]


async def test_provider_reuses_message_id_and_only_reports_total(snapshot, session, respond):
    # AI 消息 ID 和工具调用 ID 用途不同。服务复用前者时不能覆盖已有调查记录。
    replies = respond(
        turn("one", "read_file", path="a.py"),
        turn("two", "read_file", path="a.py"),
        answer={"answer": "x 为 1", "stop_reason": "ANSWER_READY", "sources": ["伪来源"]},
        usage={"input_tokens": 0, "output_tokens": 0, "total_tokens": 11},
    )
    for response in replies:
        msg = response.generations[0].message
        msg.id = "same-id"
        msg.response_metadata["token_usage"] = {"total_tokens": 11}
    session.call_tool.return_value = file_reply(snapshot, "a.py", "x = 1")
    with patch.object(ChatOpenAI, "_agenerate", side_effect=replies):
        result = await run_workflow("x 是多少？", snapshot)
    session.call_tool.assert_awaited_once()
    assert result["stop_reason"] == "ANSWER_READY"
    assert [s["path"] for s in result["sources"]] == ["a.py"]
    usage = result["usage"]
    assert (usage["model_calls"], usage["tool_requests"], usage["total_tokens"]) == (3, 2, 33)
    assert usage["input_tokens"] is None and usage["output_tokens"] is None


@pytest.mark.parametrize(
    "answer", ["null", '{"answer":', {"answer": "x", "stop_reason": "ACCESS_DENIED"}]
)
async def test_invalid_model_report_cannot_force_a_stop_reason(snapshot, session, respond, answer):
    session.call_tool.return_value = file_reply(snapshot, "a.py", "x = 1")
    turns = respond(turn("one", "read_file", path="a.py"), answer=answer)
    with patch.object(ChatOpenAI, "_agenerate", side_effect=turns):
        result = await run_workflow("查询 x", snapshot)
    assert result["stop_reason"] == "INSUFFICIENT_EVIDENCE"
    assert result["usage"]["total_tokens"] is None
    assert result["answer"] in ("x", "调查未完成，暂时无法确认。")


@pytest.mark.parametrize("valid", [True, False])
async def test_duplicate_requests_stop_early(snapshot, session, respond, valid):
    # 省略默认值和显式填写默认值是同一个动作。失败时也要能识别，且不回显参数。
    args = {"path": "a.py"} if valid else {"path": "PRIVATE", "start_line": "bad"}
    session.call_tool.return_value = file_reply(snapshot, "a.py", "x = 1")
    turns = [
        turn("first", "read_file", **args),
        turn("again", "read_file", **{"start_line": 1, "end_line": None, **args}),
        turn("repeat", "read_file", **args),
    ]
    with patch.object(ChatOpenAI, "_agenerate", side_effect=respond(*turns)) as model:
        result = await run_workflow("检查 x", snapshot)
    assert model.call_args_list[-2].kwargs.get("tools")
    assert not model.call_args.kwargs.get("tools")
    assert result["stop_reason"] == "REPEATED_ACTION"
    assert session.call_tool.await_count == int(valid)
    assert [step["error_code"] for step in result["steps"][1:]] == ["DUPLICATE_ACTION"] * 2
    assert [step["attempts"] for step in result["steps"][1:]] == [0, 0]
    assert result["usage"]["tool_requests"] == 3
    assert result["usage"]["tool_executions"] == int(valid)
    assert "PRIVATE" not in json.dumps(result)


async def test_paging_and_followup_read_are_new_actions(snapshot, session, respond):
    turns = [
        turn("first", "list_files", limit=1),
        turn("repeat", "list_files", limit=1, offset=0),
        turn("next", "list_files", limit=1, offset=1),
        turn("line1", "read_file", path="b.py", end_line=1),
        turn("line2", "read_file", path="b.py", start_line=2),
    ]
    session.call_tool.side_effect = [
        TimeoutError(),
        reply(snapshot, "list_files", files=["a.py"], total=2, next_offset=1, truncated=True),
        reply(snapshot, "list_files", files=["b.py"], total=2, next_offset=None),
        file_reply(snapshot, "b.py", "def f():", total=2),
        file_reply(snapshot, "b.py", "    return 1", line=2, total=2),
    ]
    with patch.object(ChatOpenAI, "_agenerate", side_effect=respond(*turns, answer="f 返回 1")):
        result = await run_workflow("f 返回什么？", snapshot)
    assert result["answer"] == "f 返回 1"
    assert [s["start_line"] for s in result["sources"]] == [1, 2]
    assert [s["attempts"] for s in result["steps"]] == [2, 0, 1, 1, 1]
    usage = result["usage"]
    assert (usage["tool_requests"], usage["tool_executions"], usage["tool_attempts"]) == (5, 4, 5)


async def test_last_turn_uses_question_and_sources_without_tool_protocol(
    snapshot, session, respond
):
    # 模拟模型一直查到上限，收尾不带调用历史、检索线索和原始参数。
    turns = [turn(str(i), "search_code", query=f"term-{i}") for i in range(TOOL_LIMIT - 1)]
    turns.append(turn("source", "read_file", path="a.py"))
    session.call_tool.side_effect = [
        *[reply(snapshot, "search_code", matches=[]) for _ in turns[:-1]],
        file_reply(snapshot, "a.py", "x = 12"),
    ]
    report = {"answer": "见 a.py 第 1 行，x 为 12。", "stop_reason": "ANSWER_READY"}
    with patch.object(
        ChatOpenAI, "_agenerate", side_effect=respond(*turns, answer=report)
    ) as model:
        result = await run_workflow("查询 x 的值", snapshot)
    last = model.call_args.args[0]
    assert [m.type for m in last] == ["system", "human"]
    assert "查询 x 的值" in last[-1].text and "x = 12" in last[-1].text
    assert "term-" not in last[-1].text
    assert not model.call_args.kwargs.get("tools")
    assert result["answer"] == report["answer"]
    assert result["stop_reason"] == "BUDGET_EXHAUSTED"
    assert result["usage"]["model_calls"] == TOOL_LIMIT + 1
    assert len(result["steps"]) == TOOL_LIMIT


async def test_parallel_overflow_preserves_error_details(snapshot, session, respond):
    # 框架为超额调用生成无 artifact 的反馈，命令行仍要能显示失败原因。
    calls = [{"id": str(i), "name": "list_files", "args": {}} for i in range(TOOL_LIMIT + 1)]
    session.call_tool.return_value = reply(
        snapshot, "list_files", files=[], total=0, next_offset=None
    )
    with patch.object(ChatOpenAI, "_agenerate", side_effect=respond(calls)):
        result = await run_workflow("列出文件", snapshot)
    assert result["stop_reason"] == "BUDGET_EXHAUSTED"
    assert result["usage"]["tool_requests"] == len(calls)
    assert result["usage"]["tool_executions"] == 1
    blocked = next(s for s in result["steps"] if s["call_id"] == str(TOOL_LIMIT))
    assert blocked["error_code"] == "BUDGET_EXHAUSTED"
    assert blocked["attempts"] == 0 and blocked["error_message"]


@pytest.mark.parametrize("second_id", ["second", "first", None])
async def test_parallel_calls_cannot_bypass_denial(snapshot, session, respond, second_id):
    calls = [
        {"name": "read_file", "id": "first", "args": {"path": "restricted"}},
        {"name": "list_files", "id": second_id, "args": {"token": "PRIVATE"}},
    ]
    denied = ToolExecutionResult.failure("read_file", "ACCESS_DENIED", "禁止访问")
    with (
        patch.object(ChatOpenAI, "_agenerate", side_effect=respond(calls)),
        patch.object(ToolManager, "execute", return_value=denied) as dispatch,
    ):
        result = await run_workflow("检查文件", snapshot)
    if second_id == "second":
        dispatch.assert_awaited_once_with("read_file", {"path": "restricted"})
        assert [step["error_code"] for step in result["steps"]] == ["ACCESS_DENIED", "NOT_EXECUTED"]
        assert result["stop_reason"] == "ACCESS_DENIED"
        assert result["usage"]["tool_requests"] == 2
        assert result["usage"]["tool_executions"] == 1
    else:
        dispatch.assert_not_called()
    assert "PRIVATE" not in json.dumps(result)
    assert not result["sources"]
    assert "无法确认" in result["answer"]


@pytest.mark.parametrize("tool", ["find_definition", "list_files", "read_file"])
async def test_locations_and_blank_text_are_not_implementation(snapshot, session, respond, tool):
    location = {"path": "a.py", "start_line": 3, "end_line": 4, "url": "test"}
    args, data = {
        "find_definition": (
            {"symbol": "add"},
            {
                "matches": [
                    {
                        **location,
                        "preview": "def add():",
                        "kind": "function",
                        "preview_truncated": False,
                    }
                ]
            },
        ),
        "list_files": ({}, {"files": ["a.py"], "total": 1, "next_offset": None}),
        "read_file": (
            {"path": "a.py"},
            {**location, "content": "  \n", "total_lines": 4, "next_line": None},
        ),
    }[tool]
    session.call_tool.return_value.isError = False
    session.call_tool.return_value.structuredContent = ToolExecutionResult.from_data(
        tool, {**snapshot.model_dump(mode="json"), **data}
    ).model_dump()
    calls = [{"name": tool, "id": "first", "args": args}]
    with patch.object(ChatOpenAI, "_agenerate", side_effect=respond(calls)):
        result = await run_workflow("add 在哪里，做了什么？", snapshot)
    assert not result["sources"]
    assert "没有依据的肯定结论" not in result["answer"]
    if tool != "read_file":
        assert "a.py" in result["answer"]
        assert result["steps"][0]["kind"] == "location"
    else:
        assert result["steps"][0]["kind"] == "feedback"


@pytest.mark.parametrize("malformed", ["envelope", "content", "missing_sources"])
async def test_bad_response_is_not_a_parameter_error(snapshot, session, respond, malformed):
    name = "search_docs" if malformed == "missing_sources" else "read_file"
    args = {"query": "启动"} if name == "search_docs" else {"path": "a.py"}
    data = {**snapshot.model_dump(mode="json"), "context": "PRIVATE", "matches": [{}]}
    reply = session.call_tool.return_value
    reply.isError = False
    reply.structuredContent = (
        {"status": "unknown"}
        if malformed == "envelope"
        else {
            "tool_name": name,
            "status": "success",
            "data": data,
        }
    )
    calls = [{"name": name, "id": "first", "args": args}]
    with patch.object(ChatOpenAI, "_agenerate", side_effect=respond(calls)):
        result = await run_workflow("检查配置", snapshot)
    assert result["steps"][0]["error_code"] == "INVALID_RESPONSE"
    assert result["steps"][0]["attempts"] == 1
    assert "PRIVATE" not in json.dumps(result)
    assert not result["sources"]


async def test_session_closed_on_model_error(snapshot, session, respond):
    with (
        patch.object(ChatOpenAI, "_agenerate", side_effect=TimeoutError),
        pytest.raises(TimeoutError),
    ):
        await run_workflow("检查配置", snapshot)
