"""默认使用 SQLite 和内存向量替身。显式指定独立的测试库时验证真实 PostgreSQL/Qdrant。"""

import json
import os
import unittest
from datetime import UTC, datetime, timedelta
from unittest.mock import patch
from uuid import uuid4

import httpx
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from src.database.connection import create_tables, get_sync_db
from src.database.models import Base, DocumentChunkRecord, DocumentIndex, RepositorySnapshot
from src.rag.chunker import chunk_markdown
from src.rag.embeddings import DIMENSION, EmbeddingClient
from src.rag.indexer import build_index, fail_index, prepare_index, prune_indexes
from src.rag.schemas import ProcessingResult
from src.rag.vector_store import VectorStore, point_id


class MigrationTests(unittest.TestCase):
    def test_upgrade_v2_preserves_old_records_and_can_run_twice(self):
        engine = create_engine("sqlite://")
        self.addCleanup(engine.dispose)
        # SQLite 仅验证已有表升级，跳过其它表中仅 PostgreSQL 支持的 JSONB 类型。
        with engine.begin() as conn, patch.object(Base.metadata, "create_all"):
            conn.exec_driver_sql("CREATE TABLE document_chunks (content TEXT, embedding_hash TEXT)")
            conn.exec_driver_sql("INSERT INTO document_chunks VALUES ('原文', '原有摘要')")
            create_tables(conn)
            create_tables(conn)
            row = conn.exec_driver_sql(
                "SELECT content, embedding_hash, body, layout FROM document_chunks"
            ).one()
            self.assertEqual(tuple(row), ("原文", "原有摘要", None, None))


class IndexTests(unittest.TestCase):
    def setUp(self):
        url = os.getenv("TEST_RAG_DATABASE_URL")
        engine = create_engine(url or "sqlite://")
        self.addCleanup(engine.dispose)
        if url:
            with engine.begin() as conn:
                create_tables(conn)
        else:
            Base.metadata.create_all(
                engine,
                tables=[
                    model.__table__
                    for model in (RepositorySnapshot, DocumentIndex, DocumentChunkRecord)
                ],
            )
        self.enterContext(
            patch(
                "src.database.connection.sync_session_maker",
                sessionmaker(engine, expire_on_commit=False),
            )
        )
        self.repo = uuid4()
        self.sha = "a" * 40
        self.enterContext(
            patch.dict(
                os.environ,
                EMBED_BASE_URL="https://example.org/v1",
                EMBED_MODEL_NAME="test-" + self.repo.hex,
            )
        )
        if not url:
            points = {}
            self.points = points
            batches = {}

            def write(index, records, vectors):
                for r in records:
                    pid = point_id(index.id, r.chunk_id)
                    batches.setdefault(index.id, set()).add(pid)
                    points[pid] = vectors[r.embedding_hash]

            def remove(index):
                for pid in batches.pop(index.id, set()):
                    points.pop(pid)

            store = self.enterContext(patch("src.rag.indexer.VectorStore")).return_value
            store.upsert.side_effect = write
            store.delete.side_effect = remove
            store.reuse.side_effect = lambda repo, ids: {
                k: points[p] for p, k in ids.items() if p in points
            }
            store.count.side_effect = lambda index: len(self.result.chunks)
            self.store = store
        else:
            # 不把整个进程环境传给断言，否则失败时会把服务密钥写入测试输出。
            self.assertTrue(os.getenv("QDRANT_URL"), "集成测试需要显式配置 QDRANT_URL")
            self.store = VectorStore
        self.result = ProcessingResult()
        self.enterContext(patch("src.rag.indexer.process_documents", return_value=self.result))
        self.embed = self.enterContext(
            patch.object(
                EmbeddingClient,
                "embed",
                side_effect=lambda texts: [[1.0] * DIMENSION for _ in texts],
            )
        )
        with get_sync_db() as db:
            for sha in (self.sha, "b" * 40):
                db.add(
                    RepositorySnapshot(
                        repository_id=self.repo,
                        commit_sha=sha,
                        files=1,
                        created_at=datetime.now(UTC),
                    )
                )

    def prepare(self, force=False):
        with get_sync_db() as db:
            return prepare_index(db, self.repo, self.sha, force)

    def read(self, key):
        with get_sync_db() as db:
            return db.get(DocumentIndex, key)

    @unittest.skipUnless(os.getenv("TEST_RAG_DATABASE_URL"), "需要独立的 PostgreSQL 和 Qdrant")
    def test_auto_search_after_indexing(self):
        """真实索引写入和读取，仅替换 Git 内容与外部模型调用。"""
        from concurrent.futures import ThreadPoolExecutor

        from src.database.models import Repository
        from src.rag.retriever import DocumentRetriever
        from src.repository.git_provider import GitRepository
        from src.tools.schemas import ToolContext

        with get_sync_db() as db:
            Repository.__table__.create(db.get_bind(), checkfirst=True)
            db.add(
                Repository(
                    id=self.repo,
                    url=f"https://github.com/test/{self.repo}",
                    status="READY",
                    job_id=uuid4(),
                )
            )
        text = "# Approve\nCheck draft\n\n# Create\nSubmit task"
        self.result.chunks, _ = chunk_markdown(self.repo, self.sha, "README.md", text)
        index, _ = self.prepare()
        build_index(index.id)
        self.embed.side_effect = lambda texts, **kw: [[1.0] * DIMENSION for _ in texts]

        def rank(query, documents, timeout):
            self.assertEqual(query, "怎样提交任务？")
            return [0.9 if "Submit" in doc else 0.1 for doc in documents], 20

        retriever = DocumentRetriever(ToolContext(repository_id=self.repo, commit_sha=self.sha))
        self.embed.reset_mock()
        original_search = VectorStore.search
        with (
            patch.object(GitRepository, "read_text", return_value=text) as read,
            patch("src.rag.retriever.rerank", side_effect=rank) as rerank,
            patch.object(
                VectorStore, "search", autospec=True, side_effect=original_search
            ) as query,
            ThreadPoolExecutor(max_workers=10) as pool,
        ):
            results = list(
                pool.map(lambda _: retriever.search("怎样提交任务？", top_k=1), range(10))
            )
            result = results[0]
            self.assertTrue(
                all(
                    r.status == "success" and r.data["context"] == result.data["context"]
                    for r in results
                )
            )
            read.assert_not_called()
            self.embed.assert_called_once()
            query.assert_called_once()
            rerank.assert_called_once()
            self.assertEqual(sum(r.data["rerank"]["total_tokens"] for r in results), 20)
            # 同一提交强制重建后仅能复用查询向量，候选、重排和引用都必须来自新索引。
            new, _ = self.prepare(force=True)
            build_index(new.id)
            fresh = retriever.search("怎样提交任务？")
            self.assertEqual(fresh.data["index_id"], str(new.id))
            self.assertEqual(
                fresh.data["cache"], {"embedding": "hit", "candidates": "miss", "rerank": "miss"}
            )
            self.assertEqual(query.call_count, 2)
            self.assertEqual(rerank.call_count, 2)
        self.assertEqual(result.status, "success")
        self.assertEqual(result.data["candidates"]["vector"], 2)
        self.assertEqual(result.data["rerank"]["status"], "success")
        self.assertIn("Submit task", result.data["context"])

    def test_incremental(self):
        for version, expected in (("a", 12), ("b", 1)):
            self.sha = version * 40
            text = "\n".join(f"# {i}\n段落 {i}" for i in range(12)) + version
            self.result.chunks, _ = chunk_markdown(self.repo, self.sha, "README.md", text)
            index, created = self.prepare()
            self.assertTrue(created)
            self.assertFalse(self.prepare(force=True)[1])
            build_index(index.id)
            build_index(index.id)
            active = self.read(index.id)
            self.assertTrue(active.is_active)
            self.assertEqual(active.embedded_count, expected)
            self.assertEqual(active.reused_count, 12 - expected)
            self.assertFalse(self.prepare()[1])
        self.assertEqual([len(c.args[0]) for c in self.embed.call_args_list], [10, 2, 1])
        rebuilt, _ = self.prepare(force=True)
        build_index(rebuilt.id)
        self.assertEqual(self.read(rebuilt.id).reused_count, 12)
        self.assertFalse(self.read(index.id).is_active)
        self.assertEqual(self.embed.call_count, 3)

    def test_failed_rebuild(self):
        old, _ = self.prepare()
        build_index(old.id)
        self.assertEqual(self.read(old.id).status, "READY")
        self.result.chunks, _ = chunk_markdown(self.repo, self.sha, "a.md", "内容")
        new, _ = self.prepare(True)
        with patch.object(self.store, "count", return_value=0), self.assertRaises(ValueError):
            build_index(new.id)
        fail_index(new.id, "BUILDING", "校验失败")
        self.assertTrue(self.read(old.id).is_active)
        self.assertEqual(self.read(new.id).status, "FAILED")
        self.result.skipped = [{"path": "b.md", "reason": "READ_FAILED"}]
        partial, _ = self.prepare()
        build_index(partial.id)
        self.assertEqual(self.read(partial.id).status, "PARTIAL")
        self.assertTrue(self.read(old.id).is_active)

    def test_partial_replaces_unreadable_index_version(self):
        old, _ = self.prepare()
        build_index(old.id)
        with get_sync_db() as db:
            db.get(DocumentIndex, old.id).index_version = "obsolete"
        self.result.skipped = [{"path": "b.md", "reason": "READ_FAILED"}]
        self.result.chunks, _ = chunk_markdown(self.repo, self.sha, "a.md", "内容")
        partial, created = self.prepare()
        self.assertTrue(created)
        self.assertTrue(build_index(partial.id))
        self.assertTrue(self.read(partial.id).is_active)
        self.assertFalse(self.read(old.id).is_active)

    def test_prune_after_publication(self):
        self.result.chunks, _ = chunk_markdown(self.repo, self.sha, "a.md", "内容")
        old, _ = self.prepare()
        self.assertFalse(build_index(old.id))
        middle, _ = self.prepare(True)
        self.assertTrue(build_index(middle.id))
        active, _ = self.prepare(True)
        self.assertTrue(build_index(active.id))
        prune_indexes(active.id)
        self.assertIsNotNone(self.read(old.id))

        # 连续重建时只有最早的批次已过保护期。其他提交、刚下线的批次和后续任务都要保留。
        self.sha = "b" * 40
        self.result.chunks, _ = chunk_markdown(self.repo, self.sha, "a.md", "内容")
        other, _ = self.prepare()
        build_index(other.id)
        newer, _ = self.prepare(True)
        build_index(newer.id)
        self.sha = "a" * 40
        pending, _ = self.prepare(True)
        with get_sync_db() as db:
            for batch in (old, other):
                db.get(DocumentIndex, batch.id).updated_at = datetime.now(UTC) - timedelta(minutes=2)

        with (
            patch.object(self.store, "delete", side_effect=httpx.ReadTimeout("模拟超时")),
            self.assertRaises(httpx.ReadTimeout),
        ):
            prune_indexes(active.id)
        self.assertIsNotNone(self.read(old.id))
        self.assertTrue(self.read(active.id).is_active)
        prune_indexes(active.id)
        prune_indexes(active.id)
        self.assertIsNone(self.read(old.id))
        self.assertFalse(self.read(middle.id).is_active)
        self.assertTrue(self.read(active.id).is_active)
        self.assertFalse(self.read(other.id).is_active)
        self.assertTrue(self.read(newer.id).is_active)
        self.assertEqual(self.read(pending.id).status, "PENDING")
        with get_sync_db() as db:
            self.assertIsNone(db.scalar(select(DocumentChunkRecord).filter_by(index_id=old.id)))
        if hasattr(self, "points"):
            self.assertEqual(len(self.points), 4)

    def test_delete_points_scoped_and_confirmed(self):
        index, _ = self.prepare()

        def respond(request):
            self.assertEqual(request.method, "POST")
            self.assertEqual(request.url.path, "/collections/docs/points/delete")
            self.assertEqual(request.url.params["wait"], "true")
            conditions = json.loads(request.content)["filter"]["must"]
            self.assertEqual(
                {c["key"]: c["match"]["value"] for c in conditions},
                {"repository_id": str(self.repo), "commit_sha": self.sha, "index_id": str(index.id)},
            )
            return httpx.Response(200, json={"result": {"status": "acknowledged"}})

        with (
            httpx.Client(base_url="http://test", transport=httpx.MockTransport(respond)) as client,
            self.assertRaisesRegex(ValueError, "向量清理未完成"),
        ):
            VectorStore(client, "docs").delete(index)

    def test_stale(self):
        old, _ = self.prepare()
        with get_sync_db() as db:
            db.get(DocumentIndex, old.id).updated_at = datetime.now(UTC) - timedelta(hours=1)
        new, created = self.prepare()
        self.assertTrue(created)
        build_index(old.id)
        self.assertEqual(self.read(old.id).status, "FAILED")
        self.assertFalse(self.read(new.id).is_active)

    @unittest.skipUnless(os.getenv("TEST_RAG_DATABASE_URL"), "需要独立的 PostgreSQL 测试库")
    def test_auto_index_and_queue_failure(self):
        from src.api.routes.repositories import get_index
        from src.database.models import Repository
        from src.repository.git_provider import GitRepository, Snapshot
        from src.worker.document_tasks import build_document_index
        from src.worker.repository_tasks import import_repository

        job = uuid4()
        with get_sync_db() as db:
            Repository.__table__.create(db.get_bind(), checkfirst=True)
            db.add(
                Repository(
                    id=self.repo,
                    url=f"https://github.com/test/{job}",
                    status="IMPORTING",
                    job_id=job,
                )
            )
        sha = "c" * 40
        with (
            patch.dict(os.environ, RAG_AUTO_INDEX="true"),
            patch.object(GitRepository, "sync", return_value=Snapshot(sha, [], [], 1)),
            patch.object(build_document_index, "apply_async", side_effect=OSError),
        ):
            import_repository.run(str(self.repo), str(job))
        self.assertEqual(get_index(self.repo, sha).status, "FAILED")
        with get_sync_db() as db:
            self.assertEqual(db.get(Repository, self.repo).status, "READY")
