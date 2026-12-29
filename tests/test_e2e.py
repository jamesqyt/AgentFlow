"""用同一个临时数据库贯通任务 API、同步 Worker 和异步调查。"""

import asyncio
from unittest.mock import AsyncMock, patch
from uuid import UUID, uuid4

import pytest
from celery.exceptions import Retry
from sqlalchemy.exc import OperationalError

from scripts.demo_client import show_summary
from src.database.connection import get_sync_db
from src.database.models import Task
from src.worker.celery_app import execute_workflow

pytestmark = pytest.mark.e2e


def test_database_unavailable_before_claim():
    failure = OperationalError("UPDATE", {}, Exception("private"))
    with (
        patch("src.worker.celery_app.get_sync_db", side_effect=failure),
        patch.object(execute_workflow, "retry", side_effect=Retry()) as retry,
        patch("src.worker.celery_app.run_workflow") as investigate,
        pytest.raises(Retry),
    ):
        execute_workflow.run(str(uuid4()))
    retry.assert_called_once()
    assert "private" not in str(retry.call_args.kwargs["exc"])
    investigate.assert_not_called()


async def test_old_pending_task_is_never_claimed(db_session):
    task = Task(prompt="历史任务", investigation=None)
    db_session.add(task)
    await db_session.commit()
    with patch("src.worker.celery_app.run_workflow") as investigate:
        await asyncio.to_thread(execute_workflow.run, str(task.id))
    await db_session.refresh(task)
    assert task.status == "PENDING"
    investigate.assert_not_called()


@pytest.mark.parametrize("with_review", [False, True])
async def test_submit_run_and_read(async_client, snapshot, capsys, with_review):
    """替换消息传输与模型网络，保留真实的入队顺序、领取和结果落库。"""
    scope = snapshot.model_dump(mode="json")
    source = {"path": "README.md", "start_line": 2, "end_line": 5, "url": "test"}
    summary = {
        "sources": [source],
        "open_questions": ["本机启动失败的原因"],
        "required_inputs": ["脱敏的启动日志"],
        "stop_reason": "NEEDS_USER_INPUT",
        "usage": {
            "model_calls": 2,
            "tool_requests": 1,
            "tool_executions": 1,
            "tool_attempts": 1,
            "input_tokens": None,
            "output_tokens": None,
            "total_tokens": None,
            "duration_ms": 520,
        },
    }
    if with_review:
        source.update(stage="follow_up", call_id="doc")
        summary["usage"]["model_calls"] = 5
        summary["collaboration"] = {
            "route": {"decision": "REVIEW", "reason": "尚未核对启动条件"},
            "initial_answer": "可能缺少依赖。",
            "review": {
                "verdict": "FOLLOW_UP",
                "reason": "缺少文档依据",
                "follow_up_question": "启动前需要哪些依赖？",
            },
            "follow_up": True,
            "stages": {
                "research": {"usage": {"model_calls": 1}},
                "router": {"usage": {"model_calls": 1}},
                "reviewer": {"usage": {"model_calls": 1}},
                "follow_up": {"usage": {"model_calls": 2}, "stop_reason": "NEEDS_USER_INPUT"},
            },
        }

    async def investigate(prompt, context):
        assert prompt == "如何启动？本机为什么没启动成功？"
        assert context == snapshot
        # 领取事务已提交。调查中重复收到同一任务也不能再请求模型。
        with get_sync_db() as db:
            assert db.get(Task, UUID(task_id)).status == "RUNNING"
        await asyncio.to_thread(execute_workflow.run, task_id)
        return {
            **summary,
            "evidence": ["不持久化整段原文"],
            "answer": "运行启动脚本。",
            "steps": [
                {
                    **({"stage": "follow_up"} if with_review else {}),
                    "tool": "search_docs",
                    "call_id": "doc",
                    "status": "success",
                    "error_code": None,
                    "kind": "source",
                    "attempts": 1,
                    "latency_ms": 14,
                    "args": {"query": "不持久化查询内容"},
                    "error_message": "不持久化服务异常原文",
                }
            ],
        }

    with patch.object(execute_workflow, "apply_async") as queue:
        create = await async_client.post(
            "/api/v1/tasks", json={"prompt": "如何启动？本机为什么没启动成功？", "snapshot": scope}
        )
        assert create.status_code == 202
        task_id = create.json()["task_id"]
        queue.assert_called_once_with(args=[task_id], retry=False)

    with patch("src.worker.celery_app.run_workflow", side_effect=investigate) as call:
        await asyncio.to_thread(execute_workflow.run, task_id)
        await asyncio.to_thread(execute_workflow.run, task_id)
        call.assert_awaited_once()
    response = await async_client.get(f"/api/v1/tasks/{task_id}")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "COMPLETED"
    assert data["result"] == "运行启动脚本。"
    assert data["investigation"] == {"snapshot": scope, **summary}
    assert data["agent_logs"][0]["tool"] == "search_docs"
    assert "不持久化" not in response.text
    show_summary(data["investigation"])
    output = capsys.readouterr().out
    assert "NEEDS_USER_INPUT" in output and "总 Token 未知" in output
    assert "本机启动失败的原因" in output and "脱敏的启动日志" in output
    if with_review:
        assert data["agent_logs"][0]["stage"] == "follow_up"
        assert "路由 REVIEW 尚未核对启动条件" in output
        assert "复核 FOLLOW_UP 缺少文档依据" in output
        assert "已定向补查 启动前需要哪些依赖？" in output
    else:
        assert "stage" not in data["agent_logs"][0] and "路由" not in output


async def test_no_automatic_replay_or_secret_leak(async_client, snapshot):
    with patch.object(execute_workflow, "apply_async"):
        response = await async_client.post(
            "/api/v1/tasks",
            json={
                "prompt": "确认版本",
                "snapshot": snapshot.model_dump(mode="json"),
            },
        )
    task_id = response.json()["task_id"]
    failure = AsyncMock(side_effect=ExceptionGroup("MCP", [TimeoutError("secret-from-provider")]))
    with patch("src.worker.celery_app.run_workflow", failure):
        with pytest.raises(RuntimeError, match="TimeoutError") as error:
            await asyncio.to_thread(execute_workflow.run, task_id)
        await asyncio.to_thread(execute_workflow.run, task_id)
    failure.assert_awaited_once()
    response = await async_client.get(f"/api/v1/tasks/{task_id}")
    data = response.json()
    assert data["status"] == "FAILED"
    assert data["result"] is None
    assert "TimeoutError" in data["investigation"]["error"]
    assert "secret-from-provider" not in response.text + str(error.value)
