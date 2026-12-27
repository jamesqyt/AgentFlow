"""固定快照的增量索引。外部服务调用期间不占用数据库事务。"""

import logging
import os
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from uuid import UUID

import httpx
from sqlalchemy import delete, func, select, update

from src.database.connection import get_sync_db
from src.database.models import DocumentChunkRecord, DocumentIndex, RepositorySnapshot
from src.rag.chunker import INDEX_VERSION
from src.rag.embeddings import BATCH_SIZE, DIMENSION, EmbeddingClient
from src.rag.processor import process_documents
from src.rag.vector_store import VectorStore, point_id
from src.repository.git_provider import GitRepository

# 给已经读到旧批次的检索留出时间，覆盖单次检索的 12 秒预算。
RETIRE_SECONDS = 60


def indexes(repository_id, sha):
    return select(DocumentIndex).filter_by(repository_id=repository_id, commit_sha=sha)


def prepare_index(db, repository_id: UUID, sha: str, force: bool = False):
    """创建索引"""
    # 锁定仓库快照
    if not db.get(RepositorySnapshot, (repository_id, sha), with_for_update=True):
        raise LookupError("未登记该仓库版本")
    latest = db.scalar(     # 数据库操作
        indexes(repository_id, sha)
        .order_by(DocumentIndex.created_at.desc())
        .limit(1)
        .with_for_update()
    )
    # 创建embedding客户端
    client = EmbeddingClient()
    # 检查是否存在正在执行的任务
    if latest and latest.status in ("PENDING", "BUILDING"):
        updated = latest.updated_at
        if updated.tzinfo is None:
            updated = updated.replace(tzinfo=UTC)
        if datetime.now(UTC) - updated < timedelta(minutes=30):
            return latest, False
        latest.status, latest.error = "FAILED", "索引任务超时"

    if (    # 判断已有索引能否复用
        not force
        and latest
        and latest.is_active
        and latest.status == "READY"
        and latest.embedding_version == client.version
        and latest.index_version == INDEX_VERSION
    ):
        # 返回已有的索引
        return latest, False

    # 创建一个新的索引批次
    index = DocumentIndex(
        # 在拿到快照锁后取时间，避免等待锁的事务使用更早的事务开始时间。
        created_at=datetime.now(UTC),
        repository_id=repository_id,
        commit_sha=sha,
        index_version=INDEX_VERSION,
        embedding_model=client.model,
        embedding_version=client.version,
        dimension=DIMENSION,
        collection_name=f"agentflow_docs_{client.version}_{DIMENSION}",
    )
    # 数据库操作
    db.add(index)
    db.flush()
    return index, True  # 第二个参数代表是否需要创建新的后台构建任务。


def _write_batch(index, chunks, client, store):
    """ 增量索引核心"""
    records, texts = [], {}
    tokens = {}
    for chunk in chunks:
        text = chunk.retrieval_text()
        key = sha256(f"{client.version}\n{text}".encode()).hexdigest()
        # 构建哈希、向量字典；用于后面的向量缺失判断
        texts[key] = text
        tokens[key] = chunk.token_count
        records.append(
            DocumentChunkRecord(
                index_id=index.id,
                embedding_hash=key,
                **chunk.model_dump(exclude={"repository_id", "commit_sha", "index_version"}),
            )
        )

    # 已经写完的批次即使来自失败任务也可以复用，但必须重新核对向量与仓库。
    with get_sync_db() as db:
        query = (   # 查询 PostgreSQL 中已有的向量信息
            select(
                DocumentChunkRecord.index_id,
                DocumentChunkRecord.chunk_id,
                DocumentChunkRecord.embedding_hash,
            )
            .join(DocumentIndex)
            .where(
                DocumentIndex.repository_id == index.repository_id,
                DocumentIndex.embedding_version == client.version,
                DocumentChunkRecord.embedding_hash.in_(texts.keys()),
            )
            .order_by(DocumentIndex.created_at.desc())
        )
        latest = {}
        for batch_id, chunk_id, key in db.execute(query):
            latest.setdefault(key, point_id(batch_id, chunk_id))

    # 从 Qdrant 获取真实向量
    vectors = store.reuse(index.repository_id,
                          {pid: key for key, pid in latest.items()})
    # 只计算缺失的向量
    missing = [key for key in texts if key not in vectors]
    if missing:
        vectors.update(     # 4.合并到已有向量中
            zip(missing,    # 3.建立哈希值与向量之间的映射（zip）
                client.embed([texts[key] for key in missing]),  # 1.提取需要进行向量化的文本 2.调用api
                strict=True)
            )
    # 写入两个数据库
    store.upsert(index, records, vectors)   # 首先将向量及对应身份信息写入 Qdrant。
    with get_sync_db() as db:   # 随后将原文和元数据写入 PostgreSQL，同时进行统计。
        current = db.get(DocumentIndex, index.id, with_for_update=True)
        if current.status != "BUILDING":
            raise ValueError("当前索引已失效")
        db.add_all(records)
        current.embedded_count += len(missing)  # 计算重新计算向量
        current.reused_count += len(records) - len(missing) # 和复用向量
    # 只统计实际送去计算的唯一文本，不重复分词。网络重试和厂商计费口径另算。
    return sum(tokens[key] for key in missing)


def build_index(index_id: UUID) -> bool:
    """构建并发布文档索引。仅在替换旧批次后通知 Worker 安排清理。"""
    with get_sync_db() as db:
        index = db.get(DocumentIndex, index_id, with_for_update=True)
        if not index or index.status != "PENDING":
            return False
        index.status = "BUILDING"

    client = EmbeddingClient()
    if index.embedding_version != client.version or index.index_version != INDEX_VERSION:
        raise ValueError("索引配置发生变化，请重新提交")
    # 处理文档
    result = process_documents(GitRepository(index.repository_id), index.commit_sha)
    partial = any(item["reason"] not in ("EXCLUDED", "EMPTY") for item in result.skipped)
    # 更新数据库
    with get_sync_db() as db:
        current = db.get(DocumentIndex, index.id)
        current.skipped = result.skipped
        current.chunk_count = len(result.chunks)
    if partial and not result.chunks:
        raise ValueError("文档读取失败，没有可用片段")

    submitted = 0
    if result.chunks:
        url = os.getenv("QDRANT_URL", "http://qdrant:6333")
        with httpx.Client(base_url=url, timeout=20, trust_env=False) as http:
            store = VectorStore(http, index.collection_name)
            store.ensure_collection()
            # 分批处理文档片段
            for start in range(0, len(result.chunks), BATCH_SIZE):
                submitted += _write_batch(
                    index, result.chunks[start : start + BATCH_SIZE],
                    client, store
                )
            #检查 Qdrant 中的向量数量
            if store.count(index) != len(result.chunks):
                raise ValueError("向量条数不一致")

    total = sum(chunk.token_count for chunk in result.chunks)
    logging.getLogger(__name__).info(
        "索引 %s Token 估算：原文 %d，检索文本 %d，向量复用节省 %d，提交 %d",
        index.id,
        result.raw_tokens,
        total,
        total - submitted,
        submitted,
    )

    # 和提交接口保持相同的加锁顺序。事务回滚时旧索引仍然生效。
    with get_sync_db() as db:
        db.get(RepositorySnapshot,
               (index.repository_id, index.commit_sha),
               with_for_update=True)
        current = db.get(DocumentIndex, index_id, with_for_update=True)
        if current.status != "BUILDING":
            return False
        count = db.scalar(
            select(func.count()).select_from(DocumentChunkRecord).filter_by(index_id=index_id)
        )
       # 检查 PostgreSQL 中的片段数量
        if count != current.chunk_count:
            raise ValueError("文档条数不一致")
        # 判断是否可以发布
        active = db.scalar(indexes(index.repository_id, index.commit_sha).filter_by(is_active=True))
        current.status = "PARTIAL" if partial else "READY"
        # 旧版分块已无法查询时，允许新版的部分结果生效。
        if partial and active and active.status == "READY" and active.index_version == INDEX_VERSION:
            return False
        # 正式切换索引，启用新的
        if active:
            active.is_active = False   # 停用旧索引
            active.updated_at = datetime.now(UTC)
            db.flush()
        current.is_active = True
    return active is not None


def prune_indexes(index_id: UUID):
    """清理同一提交已过保护期的旧批次，不触碰其他提交和后续重建。"""
    with get_sync_db() as db:
        current = db.get(DocumentIndex, index_id)
        if not current or not current.is_active:
            return
        retired = db.scalars(
            indexes(current.repository_id, current.commit_sha).where(
                DocumentIndex.is_active.is_(False),
                DocumentIndex.status.in_(("READY", "PARTIAL")),
                DocumentIndex.created_at < current.created_at,
                DocumentIndex.updated_at <= datetime.now(UTC) - timedelta(seconds=RETIRE_SECONDS),
            )
        ).all()

    # 已发布的批次一旦停用就不会再次启用。先完成向量删除，失败时保留数据库记录供重试。
    for old in retired:
        if old.chunk_count:
            url = os.getenv("QDRANT_URL", "http://qdrant:6333")
            with httpx.Client(base_url=url, timeout=20, trust_env=False) as http:
                VectorStore(http, old.collection_name).delete(old)
        with get_sync_db() as db:
            db.execute(delete(DocumentChunkRecord).where(DocumentChunkRecord.index_id == old.id))
            db.execute(delete(DocumentIndex).where(DocumentIndex.id == old.id))


def fail_index(index_id, status, message):
    with get_sync_db() as db:
        db.execute(
            update(DocumentIndex)
            .filter_by(id=index_id, status=status)
            .values(status="FAILED", error=message)
        )
