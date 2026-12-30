"""任务 API 测试。只替换队列投递，保留真实路由与数据库事务。"""

import asyncio
from unittest.mock import Mock
from uuid import UUID, uuid4

import pytest
from sqlalchemy import select

from src.database.connection import get_sync_db
from src.database.models import Task, TaskRound


@pytest.fixture(autouse=True)
def enqueue(monkeypatch):
    publish = Mock()
    monkeypatch.setattr("src.api.routes.tasks.execute_workflow.apply_async", publish)
    return publish


@pytest.fixture
def payload(snapshot):
    return {"prompt": "如何启动项目？", "snapshot": snapshot.model_dump(mode="json")}


async def test_health_check(async_client):
    response = await async_client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


async def test_submit_and_read_result(async_client, payload, enqueue):
    source = {"path": "README.md", "start_line": 5, "end_line": 7}

    def run_worker(*, args, retry):
        # 在投递返回前使用另一条连接读取任务，验证数据库已经提交。
        with get_sync_db() as db:
            task = db.get(Task, UUID(args[0]))
            assert task.status == "PENDING"
            assert task.investigation == {"snapshot": payload["snapshot"]}
            task.status = "COMPLETED"
            task.result = "使用 Docker Compose 启动。"
            task.investigation = {**task.investigation, "sources": [source]}
            task.agent_logs = [{"tool": "read_file"}]

    enqueue.side_effect = run_worker
    response = await async_client.post("/api/v1/tasks", json=payload)
    assert response.status_code == 202
    assert response.json()["status"] == "PENDING"
    key = response.json()["task_id"]
    enqueue.assert_called_once_with(args=[key], retry=False)

    response = await async_client.get(f"/api/v1/tasks/{key}")
    assert response.status_code == 200
    task = response.json()
    assert task["id"] == key
    assert task["prompt"] == payload["prompt"]
    assert task["status"] == "COMPLETED"
    assert task["result"] == "使用 Docker Compose 启动。"
    assert task["investigation"] == {"snapshot": payload["snapshot"], "sources": [source]}
    assert task["agent_logs"] == [{"tool": "read_file"}]


async def test_reject_invalid_requests(async_client, payload, enqueue, db_session):
    for invalid in (
        {"prompt": "旧版请求"},
        {"snapshot": payload["snapshot"]},
        {**payload, "prompt": ""},
        {**payload, "prompt": "   "},
        {**payload, "approved": True},
        {**payload, "snapshot": {**payload["snapshot"], "commit_sha": "main"}},
        {**payload, "snapshot": {**payload["snapshot"], "extra": 1}},
    ):
        response = await async_client.post("/api/v1/tasks", json=invalid)
        assert response.status_code == 422

    payload["snapshot"]["commit_sha"] = "b" * 40
    response = await async_client.post("/api/v1/tasks", json=payload)
    assert response.status_code == 404
    enqueue.assert_not_called()
    assert await db_session.scalar(select(Task)) is None


async def test_queue_unavailable(async_client, payload, enqueue, db_session):
    enqueue.side_effect = ConnectionError("private-broker-url")
    response = await async_client.post("/api/v1/tasks", json=payload)
    assert response.status_code == 503
    assert response.json() == {"detail": "调查任务入队失败"}
    task = await db_session.scalar(select(Task))
    assert task.status == "FAILED"
    assert task.investigation == {"snapshot": payload["snapshot"], "error": "调查任务入队失败"}


async def test_queue_timeout_after_claim(async_client, payload, enqueue, db_session):
    def claim_then_timeout(*, args, retry):
        with get_sync_db() as db:
            task = db.get(Task, UUID(args[0]))
            task.status = "RUNNING"
        raise TimeoutError

    enqueue.side_effect = claim_then_timeout
    response = await async_client.post("/api/v1/tasks", json=payload)
    task = await db_session.scalar(select(Task))
    assert response.status_code == 202
    assert response.json() == {"task_id": str(task.id), "status": "RUNNING"}
    assert task.status == "RUNNING"
    assert task.investigation == {"snapshot": payload["snapshot"]}


async def test_history_is_read_only(async_client, db_session):
    old = Task(prompt="旧问题", status="AWAITING_APPROVAL", investigation=None)
    db_session.add(old)
    await db_session.commit()
    path = f"/api/v1/tasks/{old.id}"
    response = await async_client.get(path)
    assert response.status_code == 200
    assert response.json()["status"] == "AWAITING_APPROVAL"
    assert response.json()["investigation"] is None
    assert (await async_client.post(f"{path}/approve", json={"approved": True})).status_code == 404


async def test_missing_task(async_client):
    assert (await async_client.get(f"/api/v1/tasks/{uuid4()}")).status_code == 404
    assert (await async_client.get("/api/v1/tasks/not-a-uuid")).status_code == 422


@pytest.fixture
async def published(db_session, payload):
    task = Task(
        prompt=payload["prompt"], status="COMPLETED", report_version=1, result="第一版",
        investigation={"snapshot": payload["snapshot"], "stop_reason": "NEEDS_USER_INPUT"},
        agent_logs=[{"tool": "read_file"}],
    )
    db_session.add(task)
    await db_session.commit()
    return task


@pytest.fixture
def material():
    return {"request_id": str(uuid4()), "expected_version": 1, "content": "超时\npassword=private"}


async def test_supplement_replay_and_versions(async_client, published, material, enqueue):
    path = f"/api/v1/tasks/{published.id}"
    request_id = UUID(material["request_id"])
    response = await async_client.post(f"{path}/supplements", json=material)
    assert response.status_code == 202
    assert response.json()["target_version"] == 2
    assert response.json()["status"] == "PENDING"
    pending = (await async_client.get(path)).json()
    assert pending["last_supplement"]["status"] == "PENDING"
    assert pending["result"] == "第一版" and not pending["can_supplement"]
    assert "超时" not in str(pending) and "private" not in str(pending)
    assert (await async_client.get(f"{path}?version=1")).json()["status"] == "COMPLETED"
    assert (await async_client.get(f"{path}?version=2")).status_code == 404
    assert (await async_client.get(f"{path}?version=0")).status_code == 422

    # 模拟 Worker 原子发布下一版，验证历史查询及完成后的重放。
    with get_sync_db() as db:
        task = db.get(Task, published.id)
        attempt = db.get(TaskRound, request_id)
        assert task.active_request_id == request_id and attempt.supplement == "超时\n[已脱敏]"
        assert task.updated_at.isoformat() == published.updated_at.replace(tzinfo=None).isoformat()
        attempt.previous_report = {
            "result": task.result, "investigation": task.investigation,
            "agent_logs": task.agent_logs, "updated_at": task.updated_at.isoformat(),
        }
        attempt.supplement = None
        attempt.status = task.status = "COMPLETED"
        task.result, task.agent_logs, task.report_version, task.active_request_id = "第二版", [], 2, None

    latest = (await async_client.get(path)).json()
    assert latest["result"] == "第二版" and latest["remaining_supplements"] == 2
    assert latest["can_supplement"] and latest["last_supplement"]["status"] == "COMPLETED"
    previous = (await async_client.get(f"{path}?version=1")).json()
    assert previous["result"] == "第一版" and not previous["can_supplement"]
    assert previous["agent_logs"] == published.agent_logs
    assert previous["investigation"] == published.investigation

    replay = await async_client.post(f"{path}/supplements", json=material)
    assert replay.status_code == 202 and replay.json()["status"] == "COMPLETED"
    for change in (
        {"expected_version": 2},
        {"content": "超时\npassword=changed"},  # 两份材料脱敏后相同，原文不同仍判冲突。
        {"request_id": str(uuid4())},
    ):
        assert (await async_client.post(f"{path}/supplements", json=material | change)).status_code == 409
    enqueue.assert_called_once_with(args=[str(published.id), str(request_id)], retry=False)


async def test_supplement_validation(async_client, published, material, enqueue):
    path = f"/api/v1/tasks/{published.id}/supplements"
    for change in (
        {"content": "  "}, {"content": "private\x00"}, {"content": "private" * 1200},
        {"content": "password=private"}, {"request_id": "private"},
        {"expected_version": True}, {"snapshot": "private"},
    ):
        response = await async_client.post(path, json=material | change)
        assert response.status_code == 422
        assert "private" not in response.text
    enqueue.assert_not_called()


@pytest.mark.parametrize("same_id", [False, True])
async def test_concurrent_supplements(async_client, published, material, enqueue, same_id):
    path = f"/api/v1/tasks/{published.id}/supplements"
    second = material if same_id else material | {"request_id": str(uuid4())}
    responses = await asyncio.gather(
        async_client.post(path, json=material), async_client.post(path, json=second)
    )
    assert sorted(r.status_code for r in responses) == [202, 202 if same_id else 409]
    enqueue.assert_called_once()


async def test_request_id_cannot_cross_tasks(async_client, db_session, published, material, enqueue):
    other = Task(
        prompt="另一项调查", status="COMPLETED", report_version=1, result="第一版",
        investigation=published.investigation,
    )
    db_session.add(other)
    await db_session.commit()
    responses = await asyncio.gather(*(
        async_client.post(f"/api/v1/tasks/{task.id}/supplements", json=material)
        for task in (published, other)
    ))
    assert sorted(r.status_code for r in responses) == [202, 409]
    assert sorted(await db_session.scalars(select(Task.status))) == ["COMPLETED", "PENDING"]
    enqueue.assert_called_once()


@pytest.mark.parametrize("claimed", [False, True])
async def test_supplement_queue_failure(async_client, published, material, enqueue, claimed):
    path = f"/api/v1/tasks/{published.id}"

    def timeout(*, args, retry):
        with get_sync_db() as db:
            attempt = db.get(TaskRound, UUID(args[1]))
            assert attempt.supplement == "超时\n[已脱敏]"
            if claimed:
                db.get(Task, UUID(args[0])).status = attempt.status = "RUNNING"
        raise TimeoutError("private")

    enqueue.side_effect = timeout
    response = await async_client.post(f"{path}/supplements", json=material)
    assert response.status_code == (202 if claimed else 503)
    current = (await async_client.get(path)).json()
    assert current["status"] == ("RUNNING" if claimed else "COMPLETED")
    assert current["result"] == "第一版" and current["remaining_supplements"] == 3
    assert current["can_supplement"] == (not claimed)
    assert "private" not in str(current)
    replay = await async_client.post(f"{path}/supplements", json=material)
    assert replay.json()["status"] == ("RUNNING" if claimed else "FAILED")
    enqueue.assert_called_once()
    if not claimed:
        with get_sync_db() as db:
            attempt = db.get(TaskRound, UUID(material["request_id"]))
            assert attempt.supplement is None and attempt.finished_at
            assert attempt.error == current["last_supplement"]["error"] == "补充调查入队失败"


async def test_legacy_supplement_and_limits(async_client, db_session, published, material, enqueue):
    path = f"/api/v1/tasks/{published.id}"
    info = published.investigation
    for version, report in (
        (4, info), (0, None), (1, info | {"stop_reason": "TOOL_LIMIT"}), (1, info | {"snapshot": {}}),
    ):
        published.report_version, published.investigation = version, report
        await db_session.commit()
        assert not (await async_client.get(path)).json()["can_supplement"]
        response = await async_client.post(
            f"{path}/supplements", json=material | {"expected_version": version or 1}
        )
        assert response.status_code == 409
    enqueue.assert_not_called()
    published.report_version, published.investigation = 0, info
    await db_session.commit()
    assert (await async_client.get(path)).json()["report_version"] == 1
    await db_session.refresh(published)
    assert published.report_version == 0
    assert (await async_client.post(f"{path}/supplements", json=material)).status_code == 202
    await db_session.refresh(published)
    assert published.report_version == 1
