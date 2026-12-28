"""只模拟工作流返回值，检查 A 组的输入隔离、记录与续跑。"""

import asyncio
import json
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from evals.repository import run


@pytest.fixture
def output(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "model-a")
    monkeypatch.setenv("LLM_API_KEY", "PRIVATE_KEY")
    monkeypatch.setenv("LLM_BASE_URL", "https://PRIVATE_HOST")
    return tmp_path / "a.jsonl"


async def test_real_runner_forwards_only_questions(output, monkeypatch):
    repo = uuid4()
    active = peak = 0
    calls = []

    async def workflow(question, context):
        nonlocal active, peak
        calls.append((question, context))
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0)
        active -= 1
        return {
            "answer": "答案",
            "sources": [
                {"path": "a.py", "start_line": 1, "end_line": 4, "content": "PRIVATE_SOURCE"}
            ],
            "steps": [
                {
                    "tool": "read_file",
                    "args": {"path": "PRIVATE_ARG"},
                    "error_message": "PRIVATE_ERROR",
                }
            ],
            "usage": {
                "model_calls": 2,
                "tool_attempts": 1,
                "duration_ms": 18,
                "debug": "PRIVATE_DEBUG",
            },
            "open_questions": ["待查项"],
            "required_inputs": ["脱敏任务标识"],
            "stop_reason": "NEEDS_USER_INPUT",
            "messages": ["PRIVATE_MESSAGES"],
        }

    monkeypatch.setattr(run, "run_workflow", workflow)
    assert await run.run(repo, output) == 0
    questions = [
        json.loads(line)["question"] for line in run.DEV.read_text(encoding="utf-8").splitlines()
    ]
    assert sorted(q for q, _ in calls) == sorted(questions)
    assert all(c.repository_id == repo and c.commit_sha == run.REV for _, c in calls)
    assert peak == 2
    raw = output.read_text(encoding="utf-8")
    assert "PRIVATE" not in raw
    rows = [json.loads(line) for line in raw.splitlines()]
    assert len({r["id"] for r in rows}) == 12
    row = rows[0]
    assert row["config"]["mode"] == "live" and row["config"]["model"] == "model-a"
    assert row["steps"] == [{"tool": "read_file"}]
    assert row["usage"]["total_tokens"] is None and row["usage"]["model_calls"] == 2
    assert row["required_inputs"] == ["脱敏任务标识"]


async def test_resume_unfinished_and_preserve_failures(output, monkeypatch, capsys):
    repo = uuid4()
    failure = ExceptionGroup("PRIVATE", [TimeoutError("PRIVATE_HOST")])
    workflow = AsyncMock(side_effect=failure)
    monkeypatch.setattr(run, "run_workflow", workflow)
    assert await run.run(repo, output, workers=1) == 12
    rows = output.read_text(encoding="utf-8").splitlines(keepends=True)
    assert "PRIVATE" not in "".join(rows) + capsys.readouterr().out
    assert all(json.loads(r)["error_type"] == "TimeoutError" for r in rows)
    # 模拟只写完前十题就退出。已记录的失败也有成本，续跑只请求最后两题。
    output.write_text("".join(rows[:10]), encoding="utf-8")
    workflow.reset_mock()
    assert await run.run(repo, output, workers=1) == 12
    assert await run.run(repo, output, workers=1) == 12
    assert workflow.await_count == 2
    assert output.read_text(encoding="utf-8") == "".join(rows)


@pytest.mark.parametrize(
    "change", ["model", "endpoint", "snapshot", "budget", "duplicate", "partial"]
)
async def test_invalid_resume_never_runs_or_changes_file(output, monkeypatch, change):
    repo = uuid4()
    workflow = AsyncMock(side_effect=TimeoutError)
    monkeypatch.setattr(run, "run_workflow", workflow)
    await run.run(repo, output)
    workflow.reset_mock()
    if change == "model":
        monkeypatch.setenv("LLM_MODEL", "model-b")
    elif change == "endpoint":
        monkeypatch.setenv("LLM_BASE_URL", "https://other.invalid/api")
    elif change == "snapshot":
        repo = uuid4()
    elif change == "budget":
        monkeypatch.setattr(run, "TOOL_LIMIT", 10)
    else:
        with output.open("ab") as stream:
            stream.write(output.read_bytes() if change == "duplicate" else b'{"question":')
    original = output.read_bytes()
    with pytest.raises(ValueError, match="第 .* 行"):
        await run.run(repo, output)
    assert output.read_bytes() == original
    workflow.assert_not_awaited()
