"""任务接口和数据库测试使用本地临时 SQLite，互不共享数据。"""

from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import create_engine
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.orm import sessionmaker

from src.database import connection
from src.database.models import RepositorySnapshot
from src.tools.schemas import ToolContext


@pytest.fixture
async def test_engine(tmp_path, monkeypatch):
    # API 与 Worker 连接同一文件，能检测出提交前投递导致的任务不可见问题。
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'tasks.db'}")
    worker = create_engine(engine.url.set(drivername="sqlite"))
    monkeypatch.setattr(
        connection, "async_session_maker", async_sessionmaker(engine, expire_on_commit=False)
    )
    monkeypatch.setattr(
        connection, "sync_session_maker", sessionmaker(worker, expire_on_commit=False)
    )
    try:
        async with engine.begin() as conn:
            await conn.run_sync(connection.create_tables)
        yield engine
    finally:
        await engine.dispose()
        worker.dispose()


@pytest.fixture
async def db_session(test_engine):
    async with connection.async_session_maker() as session:
        yield session


@pytest.fixture
async def snapshot(db_session):
    context = ToolContext(repository_id=uuid4(), commit_sha="a" * 40)
    db_session.add(RepositorySnapshot(**context.model_dump(), files=1))
    await db_session.commit()
    return context


@pytest.fixture
async def async_client(test_engine):
    from src.api.main import app

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        yield client
