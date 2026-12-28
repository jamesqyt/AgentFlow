"""任务 API 测试。只替换队列投递，保留真实路由与数据库事务。"""

from unittest.mock import Mock
from uuid import UUID, uuid4

import pytest
from sqlalchemy import select

from src.database.connection import get_sync_db
from src.database.models import Task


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
