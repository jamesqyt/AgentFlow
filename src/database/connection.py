"""Database connection and session management."""

import os
from collections.abc import AsyncGenerator
from contextlib import contextmanager

from sqlalchemy import create_engine, inspect
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import Session, sessionmaker

from .models import Base

# Get database URL from environment, convert to async driver
DATABASE_URL = os.environ.get(
    "DATABASE_URL",
    "postgresql://user:password@db:5432/agent_db"
)

# Convert postgresql:// to postgresql+asyncpg:// for async support
if DATABASE_URL.startswith("postgresql://"):
    ASYNC_DATABASE_URL = DATABASE_URL.replace(
        "postgresql://", "postgresql+asyncpg://", 1
    )
else:
    ASYNC_DATABASE_URL = DATABASE_URL

# Create async engine for API
engine = create_async_engine(
    ASYNC_DATABASE_URL,
    echo=False,  # Set to True for SQL debugging
    pool_pre_ping=True,  # Verify connections before use
)

# Async session factory for API
async_session_maker = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
)

# Create sync engine for Celery workers (to avoid event loop issues)
sync_engine = create_engine(
    DATABASE_URL,
    echo=False,
    pool_pre_ping=True,
)

# Sync session factory for Celery workers
sync_session_maker = sessionmaker(
    sync_engine,
    class_=Session,
    expire_on_commit=False,
)


async def get_db() -> AsyncGenerator[AsyncSession]:
    """由写入方显式提交，退出时关闭会话并回滚尚未提交的事务。"""
    async with async_session_maker() as session:
        yield session


@contextmanager
def get_sync_db():
    """
    Context manager for sync database sessions (for Celery workers).

    Usage:
        with get_sync_db() as db:
            task = db.query(Task).filter_by(id=task_id).first()
    """
    session = sync_session_maker()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def create_tables(conn) -> None:
    """新库直接建表，已有表只补缺失的列，不改写旧任务或索引。"""
    Base.metadata.create_all(conn)
    inspector = inspect(conn)
    postgres = conn.dialect.name == "postgresql"
    guard = "IF NOT EXISTS " if postgres else ""
    additions = {
        "document_chunks": {"body": "TEXT", "layout": "JSON"},
        "tasks": {
            "investigation": "JSONB" if postgres else "JSON",
            "report_version": "INTEGER NOT NULL DEFAULT 0",
            "active_request_id": "UUID" if postgres else "CHAR(32)",
            "run_started_at": "TIMESTAMPTZ" if postgres else "DATETIME",
            "heartbeat_at": "TIMESTAMPTZ" if postgres else "DATETIME",
        },
    }
    for table, columns in additions.items():
        if not inspector.has_table(table):
            continue
        existing = {column["name"] for column in inspector.get_columns(table)}
        for name, kind in columns.items():
            if name not in existing:
                conn.exec_driver_sql(f"ALTER TABLE {table} ADD COLUMN {guard}{name} {kind}")


async def init_db() -> None:
    """
    Initialize database tables.

    Creates all tables defined in the models if they don't exist.
    Call this on application startup.
    """
    async with engine.begin() as conn:
        await conn.run_sync(create_tables)


async def close_db() -> None:
    """Close database connections. Call on application shutdown."""
    await engine.dispose()
