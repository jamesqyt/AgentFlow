"""任务读写与旧库升级。"""

from uuid import uuid4

from sqlalchemy import create_engine, select

from src.database.connection import create_tables
from src.database.crud import create_task, get_task
from src.database.models import Task, TaskStatus


async def test_create_task(db_session, snapshot):
    task = await create_task(db_session, "如何启动项目？", snapshot)
    db_session.expunge_all()
    saved = await get_task(db_session, task.id)
    assert saved.prompt == "如何启动项目？"
    assert saved.status == TaskStatus.PENDING.value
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
        row = conn.exec_driver_sql("SELECT status, result, investigation FROM tasks").one()
        assert tuple(row) == ("AWAITING_APPROVAL", "旧记录", None)
    engine.dispose()
