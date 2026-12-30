"""任务读写与旧库升级。"""

from datetime import UTC, datetime, timedelta
from uuid import uuid4

from sqlalchemy import create_engine, select

from src.database.connection import create_tables
from src.database.crud import create_task, get_task, recover_stalled_tasks
from src.database.models import Task, TaskStatus


async def test_create_task(db_session, snapshot):
    task = await create_task(db_session, "如何启动项目？", snapshot)
    db_session.expunge_all()
    saved = await get_task(db_session, task.id)
    assert saved.prompt == "如何启动项目？"
    assert saved.status == TaskStatus.PENDING.value
    assert saved.report_version == 0 and saved.active_request_id is None
    assert saved.investigation == {"snapshot": snapshot.model_dump(mode="json")}
    assert saved.result is None
    assert saved.agent_logs == []
    assert saved.created_at and saved.updated_at
    assert await get_task(db_session, uuid4()) is None


async def test_snapshot_must_match_repository_and_commit(db_session, snapshot):
    for change in ({"repository_id": uuid4()}, {"commit_sha": "b" * 40}):
        assert await create_task(db_session, "问题", snapshot.model_copy(update=change)) is None
    assert await db_session.scalar(select(Task)) is None


def test_upgrade_preserves_old_task():
    engine = create_engine("sqlite://")
    with engine.begin() as conn:
        conn.exec_driver_sql("CREATE TABLE tasks (status TEXT, result TEXT)")
        conn.exec_driver_sql("INSERT INTO tasks VALUES ('AWAITING_APPROVAL', '旧记录')")
        create_tables(conn)
        create_tables(conn)
        row = conn.exec_driver_sql(
            "SELECT status, result, investigation, report_version, active_request_id, "
            "run_started_at, heartbeat_at FROM tasks"
        ).one()
        assert tuple(row) == ("AWAITING_APPROVAL", "旧记录", None, 0, None, None, None)
        assert conn.exec_driver_sql("SELECT COUNT(*) FROM task_rounds").scalar() == 0
    engine.dispose()


async def test_recover_only_missing_heartbeat(db_session, snapshot):
    """排队时间、报告时间和执行时长都不能替代本轮心跳。"""
    now = datetime.now(UTC)
    old = now - timedelta(days=1)
    info = {"snapshot": snapshot.model_dump(mode="json")}
    live, lost, upgrading, queued, legacy = [
        Task(
            prompt="检查心跳", investigation=info, status="RUNNING",
            created_at=old, updated_at=old, run_started_at=old, heartbeat_at=beat,
        )
        for beat in (now, old, None, None, None)
    ]
    queued.status = "PENDING"
    queued.run_started_at = upgrading.run_started_at = None
    legacy.investigation = None
    db_session.add_all([live, lost, upgrading, queued, legacy])
    await db_session.commit()
    await db_session.run_sync(recover_stalled_tasks)
    await db_session.commit()
    for task in (live, lost, upgrading, queued, legacy):
        await db_session.refresh(task)
    assert live.status == "RUNNING" and queued.status == "PENDING"
    assert lost.status == "FAILED" and "心跳超时" in lost.investigation["error"]
    assert lost.heartbeat_at is None and lost.run_started_at is None
    assert upgrading.status == "RUNNING" and upgrading.heartbeat_at is not None
    assert upgrading.updated_at == old.replace(tzinfo=None)
    assert legacy.status == "RUNNING" and legacy.heartbeat_at is None
