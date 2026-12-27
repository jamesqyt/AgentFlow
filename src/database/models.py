"""SQLAlchemy models for the multi-agent system.数据库表结构"""

import enum
import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import JSON, DateTime, ForeignKey, ForeignKeyConstraint, Index, Text, func, text
from sqlalchemy.dialects.postgresql import JSONB, TIMESTAMP, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class TaskStatus(str, enum.Enum):
    """Possible states for a task in the workflow."""
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    RESEARCHING = "RESEARCHING"
    WRITING = "WRITING"
    AWAITING_APPROVAL = "AWAITING_APPROVAL"
    RESUMED = "RESUMED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy models."""
    pass


class Repository(Base):
    __tablename__ = "repositories"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    url: Mapped[str] = mapped_column(Text, unique=True)
    revision: Mapped[str | None]
    commit_sha: Mapped[str | None]
    branches: Mapped[list[str]] = mapped_column(JSONB, default=list)
    tags: Mapped[list[str]] = mapped_column(JSONB, default=list)
    status: Mapped[str]
    error: Mapped[str | None]
    job_id: Mapped[uuid.UUID]
    updated_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True), server_default=text("NOW()"), onupdate=text("NOW()")
    )


class RepositorySnapshot(Base):
    """ 仓库快照，一个固定提交的仓库版本"""
    __tablename__ = "repository_snapshots"

    repository_id: Mapped[uuid.UUID] = mapped_column(primary_key=True)
    commit_sha: Mapped[str] = mapped_column(primary_key=True)
    files: Mapped[int]
    created_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), server_default=text("NOW()"))


class DocumentIndex(Base):
    """	记录针对某个版本进行的一次索引构建。"""

    __tablename__ = "document_indexes"
    __table_args__ = (
        ForeignKeyConstraint(["repository_id", "commit_sha"],
                             ["repository_snapshots.repository_id", "repository_snapshots.commit_sha"]),
        Index("ix_document_snapshot", "repository_id", "commit_sha", "created_at"),
        Index("uq_active_document_index", "repository_id",
              "commit_sha", unique=True,
              postgresql_where=text("is_active"),
              sqlite_where=text("is_active")),
    )
    # 身份信息
    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    repository_id: Mapped[uuid.UUID]
    commit_sha: Mapped[str]
    # 构建配置
    index_version: Mapped[str]
    embedding_model: Mapped[str]
    embedding_version: Mapped[str]
    dimension: Mapped[int]
    collection_name: Mapped[str]

    status: Mapped[str] = mapped_column(default="PENDING")      # 当前索引的构建状态   描述一次构建任务的执行情况。
    is_active: Mapped[bool] = mapped_column(default=False)      # 当前索引是否正在提供检索服务     决定用户查询时使用哪一次构建的结果

    chunk_count: Mapped[int] = mapped_column(default=0)     # 本次处理得到的文档片段数量
    embedded_count: Mapped[int] = mapped_column(default=0)  	# 实际需要新计算向量的文本数量
    reused_count: Mapped[int] = mapped_column(default=0)    # 复用向量或通过去重避免计算的片段数量

    skipped: Mapped[list[dict]] = mapped_column(JSON, default=list)
    error: Mapped[str | None]
    # 时间记录
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

class DocumentChunkRecord(Base):
    """	保存该次构建产生的文档片段。"""

    __tablename__ = "document_chunks"

    index_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("document_indexes.id"), primary_key=True)
    chunk_id: Mapped[uuid.UUID] = mapped_column(primary_key=True)
    path: Mapped[str]
    heading_path: Mapped[list[str]] = mapped_column(JSON)
    start_line: Mapped[int]
    end_line: Mapped[int]
    content: Mapped[str] = mapped_column(Text)
    # v3 起保存整篇解析时的清洗正文和块边界，仅供本地检索与引用定位。
    body: Mapped[str] = mapped_column(Text)
    layout: Mapped[list] = mapped_column(JSON)
    prefix: Mapped[str]
    content_hash: Mapped[str]
    embedding_hash: Mapped[str] = mapped_column(index=True)
    token_count: Mapped[int]

class Task(Base):
    """
    Task model representing an agent workflow session.
    
    Matches the required schema from project requirements:
    - id: UUID PRIMARY KEY
    - prompt: TEXT NOT NULL
    - status: VARCHAR(50) NOT NULL
    - result: TEXT NULL
    - agent_logs: JSONB NULL
    - created_at: TIMESTAMP WITH TIME ZONE NOT NULL
    - updated_at: TIMESTAMP WITH TIME ZONE NOT NULL
    """
    __tablename__ = "tasks"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        server_default=text("gen_random_uuid()"),
    )
    prompt: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(
        nullable=False,
        default=TaskStatus.PENDING.value,
    )
    result: Mapped[str | None] = mapped_column(Text, nullable=True)
    agent_logs: Mapped[list[dict[str, Any]] | None] = mapped_column(
        JSONB, nullable=True, default=list
    )
    created_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        server_default=text("NOW()"),
    )
    updated_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        server_default=text("NOW()"),
        onupdate=lambda: datetime.now(timezone.utc),
    )

    def __repr__(self) -> str:
        return f"<Task(id={self.id}, status={self.status})>"
