"""在 Worker 内检查生效索引。只读现有向量，不调用 Embedding API。"""

import argparse
import os
from uuid import UUID

import httpx
from sqlalchemy import func, select

from src.database.connection import get_sync_db
from src.database.models import DocumentChunkRecord
from src.rag.indexer import indexes
from src.rag.vector_store import VectorStore


def main():
    parser = argparse.ArgumentParser(description="核对 PostgreSQL 和 Qdrant 的生效索引")
    parser.add_argument("repository_id", type=UUID)
    parser.add_argument("commit_sha")
    args = parser.parse_args()
    with get_sync_db() as db:
        index = db.scalar(indexes(args.repository_id, args.commit_sha).filter_by(is_active=True))
        if not index:
            raise SystemExit("该快照暂无生效索引，请先通过 API 查询构建状态")
        rows = db.scalar(
            select(func.count()).select_from(DocumentChunkRecord).filter_by(index_id=index.id)
        )

    points = 0
    if index.chunk_count:
        with httpx.Client(
            base_url=os.getenv("QDRANT_URL", "http://qdrant:6333"), trust_env=False
        ) as http:
            points = VectorStore(http, index.collection_name).count(index)
    print(
        f"索引 {index.id}  状态 {index.status}  模型 {index.embedding_model}  维度 {index.dimension}"
    )
    print(f"新计算 {index.embedded_count}  复用 {index.reused_count}  文档 {rows}  向量 {points}")
    if rows != points or rows != index.chunk_count:
        raise SystemExit("索引数量不一致，请检查或重新构建")


if __name__ == "__main__":
    main()
