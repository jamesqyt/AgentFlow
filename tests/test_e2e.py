"""用同一个临时数据库贯通任务 API、同步 Worker 和异步调查。"""

import asyncio
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, patch
from uuid import UUID, uuid4

import asyncpg
import pytest
from celery.exceptions import Retry
from sqlalchemy import update
from sqlalchemy.exc import InterfaceError, OperationalError
from sqlalchemy.exc import TimeoutError as PoolTimeout

from scripts.demo_client import show_summary
from src.database.connection import get_sync_db
from src.database.crud import recover_stalled_tasks
from src.database.models import Task, TaskRound
from src.shared.redaction import redact
from src.worker.celery_app import execute_workflow

pytestmark = pytest.mark.e2e


@pytest.mark.parametrize(("retries", "delay", "failure"), [
    (0, 3, OperationalError("UPDATE", {}, Exception("private"))),
    (2, 12, OperationalError("UPDATE", {}, Exception("private"))),
    (3, 24, InterfaceError("UPDATE", {}, Exception("private"))),
    (8, 60, PoolTimeout("private")),
])
def test_database_unavailable_before_claim(retries, delay, failure):
    """走 Celery 自身的重试判断，验证超过旧上限后仍保留同一条消息。"""
    args = [str(uuid4()), str(uuid4())]
    with (
        patch("src.worker.celery_app.get_sync_db", side_effect=failure),
        patch("src.worker.celery_app.run_workflow") as investigate,
        pytest.raises(Retry) as retry,
    ):
        execute_workflow.apply(args=args, retries=retries, throw=True)
    assert retry.value.when == delay
    assert retry.value.sig.args == tuple(args)
    assert "private" not in str(retry.value.exc)
    investigate.assert_not_called()


async def test_monitor_survives_connection_refusal(test_engine, monkeypatch):
    """首次连接被拒后，下一轮应能在同一个巡检协程中恢复。"""
    from src.api import main

    monkeypatch.setattr(main, "HEARTBEAT_SECONDS", 0.01)
    maker = main.connection.async_session_maker
    recovered = asyncio.Event()
    with (
        patch.object(maker, "begin", side_effect=[asyncpg.TooManyConnectionsError(), maker.begin()]),
        patch.object(main, "recover_stalled_tasks", side_effect=lambda db: recovered.set()),
    ):
        monitor = asyncio.create_task(main._monitor_tasks())
        try:
            await asyncio.wait_for(recovered.wait(), timeout=3)
        finally:
            monitor.cancel()
            with pytest.raises(asyncio.CancelledError):
                await monitor


async def test_old_pending_task_is_never_claimed(db_session):
    task = Task(prompt="历史任务", investigation=None)
    db_session.add(task)
    await db_session.commit()
    with patch("src.worker.celery_app.run_workflow") as investigate:
        await asyncio.to_thread(execute_workflow.run, str(task.id))
    await db_session.refresh(task)
    assert task.status == "PENDING"
    investigate.assert_not_called()


async def test_heartbeat_and_automatic_recovery(db_session, snapshot, monkeypatch):
    """缩短测试的巡检间隔，用数据库时间模拟心跳失联，不需要真的等待五分钟。"""
    from src.api import main

    task = Task(prompt="慢任务", investigation={"snapshot": snapshot.model_dump(mode="json")})
    db_session.add(task)
    await db_session.commit()
    old = datetime.now(UTC) - timedelta(hours=1)
    monkeypatch.setattr("src.worker.celery_app.HEARTBEAT_SECONDS", 0.03)
    monkeypatch.setattr(main, "HEARTBEAT_SECONDS", 0.03)
    monkeypatch.setattr(main.connection, "init_db", AsyncMock())
    monkeypatch.setattr(main.connection, "close_db", AsyncMock())

    async def slow_model(*args):
        with get_sync_db() as db:
            db.execute(
                update(Task).where(Task.id == task.id)
                .values(run_started_at=old, heartbeat_at=old, updated_at=Task.updated_at)
            )
        async with asyncio.timeout(3):
            while True:
                await asyncio.sleep(0.02)
                with get_sync_db() as db:
                    live = db.get(Task, task.id)
                    if live.heartbeat_at > live.run_started_at:
                        break
        with get_sync_db() as db:
            recover_stalled_tasks(db)
            assert db.get(Task, task.id).status == "RUNNING"
        # 模拟进程中断，跳过普通 Exception 处理，保留已提交的 RUNNING 状态。
        raise SystemExit()

    with patch("src.worker.celery_app.run_workflow", slow_model), pytest.raises(SystemExit):
        await asyncio.to_thread(execute_workflow.run, str(task.id))
    await db_session.refresh(task)
    assert task.status == "RUNNING"
    task.heartbeat_at = old
    await db_session.commit()
    async with main.lifespan(main.app), asyncio.timeout(3):
        while task.status == "RUNNING":
            await asyncio.sleep(0.02)
            await db_session.refresh(task)
    assert task.status == "FAILED" and "心跳超时" in task.investigation["error"]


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


def test_log_redaction_preserves_diagnostic_ids():
    text = """task_id=A worker_pid=1278
Authorization: Bearer secret1
{"LLM_API_KEY": "secret2", "refresh_token": "secret3"}
postgresql://user:secret4@db/app
-----BEGIN PRIVATE KEY-----
secret5
-----END PRIVATE KEY-----
password=abc;secret6&other
api key: secret7
用户token=secret8"""
    cleaned = redact(text)
    assert "task_id=A worker_pid=1278" in cleaned and "secret" not in cleaned


@pytest.fixture
async def report_url(async_client, snapshot):
    """从真实 API 建立首版，后续各轮使用独立的数据库连接。"""
    with patch.object(execute_workflow, "apply_async"):
        created = await async_client.post(
            "/api/v1/tasks", json={"prompt": "恢复失败", "snapshot": snapshot.model_dump(mode="json")}
        )
    task_id = created.json()["task_id"]
    first = {
        "answer": "V1", "open_questions": [], "required_inputs": ["任务标识"],
        "sources": [{"path": "workflow.py", "start_line": 2, "end_line": 5}],
        "steps": [], "stop_reason": "NEEDS_USER_INPUT",
        "usage": {"model_calls": 2, "total_tokens": None, "duration_ms": 70},
    }
    with patch("src.worker.celery_app.run_workflow", return_value=first):
        await asyncio.to_thread(execute_workflow.run, task_id)
    return f"/api/v1/tasks/{task_id}"


@pytest.mark.parametrize("late_failure", [False, True])
async def test_recovered_worker_cannot_finish_new_request(async_client, report_url, late_failure):
    """旧 Worker 失联后，用户可以用新请求继续同一版；旧请求迟到也不能再写入。"""
    task_id = report_url.split("/")[-1]
    key = UUID(task_id)
    first, second = uuid4(), uuid4()
    payload = {"expected_version": 1, "request_id": str(first), "content": "进程重启"}
    before = (await async_client.get(report_url + "?version=1")).json()
    with patch.object(execute_workflow, "apply_async"):
        assert (await async_client.post(report_url + "/supplements", json=payload)).status_code == 202

    async def investigate(*args, **kwargs):
        with get_sync_db() as db:
            task = db.get(Task, key)
            assert task.run_started_at and task.heartbeat_at and task.status == "RUNNING"
            db.execute(
                update(Task).where(Task.id == key).values(
                    heartbeat_at=datetime.now(UTC) - timedelta(hours=1), updated_at=Task.updated_at
                )
            )
        with get_sync_db() as db:
            recover_stalled_tasks(db)
        with get_sync_db() as db:
            task = db.get(Task, key)
            old = db.get(TaskRound, first)
            assert task.status == "COMPLETED" and task.active_request_id is None
            assert task.updated_at.isoformat() == before["updated_at"]
            assert old.status == "FAILED" and old.supplement is None and old.finished_at
            assert old.previous_report is None and "心跳超时" in old.error
            # 模拟另一台 Worker 已经领取同一版本的新请求。
            task.status, task.active_request_id = "RUNNING", second
            task.run_started_at = task.heartbeat_at = datetime.now(UTC)
            task.updated_at = Task.updated_at
            db.add(TaskRound(
                id=second, task_id=key, base_version=1, status="RUNNING",
                content_hash="test", supplement="第二次补充",
            ))
        if late_failure:
            raise TimeoutError()
        return {
            "answer": "迟到的旧结果", "stop_reason": "ANSWER_READY", "sources": [],
            "open_questions": [], "required_inputs": [], "steps": [], "usage": {},
            "diagnosis_update": {"base_version": 1, "observation_summary": "旧材料"},
        }

    with patch("src.worker.celery_app.run_workflow", side_effect=investigate) as run:
        if late_failure:
            with pytest.raises(RuntimeError, match="TimeoutError"):
                await asyncio.to_thread(execute_workflow.run, task_id, str(first))
        else:
            await asyncio.to_thread(execute_workflow.run, task_id, str(first))
        await asyncio.to_thread(execute_workflow.run, task_id, str(first))
        run.assert_awaited_once()
    assert (await async_client.get(report_url + "?version=1")).json() == before
    current = (await async_client.get(report_url)).json()
    assert current["status"] == "RUNNING" and current["report_version"] == 1
    assert current["last_supplement"]["request_id"] == str(second)
    assert current["last_supplement"]["status"] == "RUNNING"


async def test_supplement_three_rounds(async_client, report_url, snapshot):
    task_id = report_url.split("/")[-1]
    old_id = None
    reports = []
    for version in range(1, 4):
        reports.append((await async_client.get(f"{report_url}?version={version}")).json())
        request_id = str(uuid4())
        payload = {
            "expected_version": version, "request_id": request_id,
            "content": f"worker_pid={version} task_id=A password=private",
        }
        with patch.object(execute_workflow, "apply_async") as queue:
            response = await async_client.post(report_url + "/supplements", json=payload)
            assert response.status_code == 202
            queue.assert_called_once_with(args=[task_id, request_id], retry=False)
        pending = (await async_client.get(report_url)).json()
        assert pending["status"] == "PENDING" and pending["result"] == f"V{version}"
        assert pending["last_supplement"]["request_id"] == request_id
        assert (await async_client.get(f"{report_url}?version={version}")).json() == reports[-1]

        async def investigate(prompt, context, *, continuation, version=version, request_id=request_id):
            assert prompt == "恢复失败" and context == snapshot
            assert continuation["base_version"] == version
            assert continuation["previous_answer"] == f"V{version}"
            assert continuation["previous_observations"] == [f"观察{i}" for i in range(1, version)]
            assert continuation["previous_sources"][0]["version"] == 1
            material = continuation["new_observation"]
            assert f"worker_pid={version}" in material and "private" not in material
            with get_sync_db() as db:
                assert db.get(TaskRound, UUID(request_id)).status == "RUNNING"
            await asyncio.to_thread(execute_workflow.run, task_id, request_id)
            return {
                "answer": f"V{version + 1}", "open_questions": [], "required_inputs": [],
                "stop_reason": "ANSWER_READY", "sources": [], "steps": [],
                "diagnosis_update": {
                    "base_version": version, "observation_summary": f"观察{version}",
                    "change_reason": "调整了排查顺序",
                },
                "collaboration": {"initial_answer": material, "route": {"reason": "token=private"}},
                "usage": {"model_calls": 3, "total_tokens": 100, "duration_ms": 20},
            }

        with patch("src.worker.celery_app.run_workflow", side_effect=investigate) as run:
            # 初次消息、过期请求和同一请求重复投递均不能抢占本轮。
            await asyncio.to_thread(execute_workflow.run, task_id, old_id)
            run.assert_not_called()
            await asyncio.to_thread(execute_workflow.run, task_id, request_id)
            await asyncio.to_thread(execute_workflow.run, task_id, request_id)
            run.assert_awaited_once()
        old_id = request_id
        response = await async_client.get(report_url)
        assert "private" not in response.text and "worker_pid" not in response.text
        current = response.json()
        assert current["status"] == "COMPLETED" and current["result"] == f"V{version+1}"
        assert current["last_supplement"]["status"] == "COMPLETED"
        assert current["report_version"] == version + 1
        assert current["remaining_supplements"] == 3 - version
        assert current["can_supplement"] == (version < 3)
        info = current["investigation"]
        assert info["sources"] == [] and info["previous_sources"][0]["version"] == 1
        assert info["cumulative_usage"] == {
            "model_calls": 2 + 3 * version, "duration_ms": 70 + 20 * version, "total_tokens": None
        }
        with get_sync_db() as db:
            assert db.get(TaskRound, UUID(request_id)).supplement is None
        with patch.object(execute_workflow, "apply_async") as queue:
            replay = await async_client.post(report_url + "/supplements", json=payload)
            assert replay.json()["status"] == "COMPLETED"
            queue.assert_not_called()
    for i, report in enumerate(reports, 1):
        assert (await async_client.get(f"{report_url}?version={i}")).json() == report


@pytest.mark.parametrize("failure", ["SCOPE_MISMATCH", "ACCESS_DENIED", "timeout", "redacted", "archive"])
async def test_failed_supplement_keeps_previous_report(async_client, report_url, failure):
    task_id = report_url.split("/")[-1]
    request_id = str(uuid4())
    data = {"expected_version": 1, "request_id": request_id, "content": "worker_pid=3"}
    previous = (await async_client.get(report_url)).json()
    with patch.object(execute_workflow, "apply_async"):
        assert (await async_client.post(report_url + "/supplements", json=data)).status_code == 202
    run = AsyncMock(return_value={"stop_reason": failure})
    if failure == "timeout":
        run.side_effect = TimeoutError("private")
    if failure == "redacted":
        run.return_value = {"stop_reason": "ANSWER_READY", "answer": "password=private"}
    if failure == "archive":
        # 让新报告更新成功、旧报告归档失败，检查两者是否真的在同一个事务里。
        with get_sync_db() as db:
            db.connection().exec_driver_sql(
                "CREATE TRIGGER reject_archive BEFORE UPDATE OF previous_report ON task_rounds "
                "BEGIN SELECT RAISE(ABORT, 'private'); END"
            )
        run.return_value = {
            "stop_reason": "ANSWER_READY", "answer": "V2", "open_questions": [],
            "required_inputs": [], "sources": [], "steps": [], "usage": {},
            "diagnosis_update": {"base_version": 1, "observation_summary": "已核对进程"},
        }
    with patch("src.worker.celery_app.run_workflow", run), pytest.raises(RuntimeError):
        await asyncio.to_thread(execute_workflow.run, task_id, request_id)
    response = await async_client.get(report_url)
    assert "private" not in response.text
    current = response.json()
    if failure == "redacted":
        assert "ValueError" in current["last_supplement"]["error"]
    if failure == "archive":
        assert "IntegrityError" in current["last_supplement"]["error"]
    assert current.pop("last_supplement")["status"] == "FAILED"
    previous.pop("last_supplement")
    assert current == previous
    assert (await async_client.get(report_url + "?version=2")).status_code == 404
    with get_sync_db() as db:
        failed = db.get(TaskRound, UUID(request_id))
        assert failed.supplement is None and failed.previous_report is None
    with patch.object(execute_workflow, "apply_async") as queue:
        assert (await async_client.post(report_url + "/supplements", json=data)).json()["status"] == "FAILED"
        data["request_id"] = str(uuid4())
        assert (await async_client.post(report_url + "/supplements", json=data)).status_code == 202
        queue.assert_called_once()
