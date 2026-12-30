"""离线验证关键词、混合检索、范围隔离及异常降级。"""

import json
import os
import unittest
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

import httpx
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.database.connection import get_sync_db
from src.database.models import DocumentChunkRecord, DocumentIndex
from src.rag.chunker import INDEX_VERSION, chunk_markdown
from src.rag.indexer import _write_batch
from src.rag.keyword import _CACHE, BM25Index, _load_index, keyword_index, tokenize
from src.rag.retriever import DocumentRetriever, _rerank_candidates, rrf_fusion
from src.rag.vector_store import VectorStore, point_id
from src.repository.git_provider import GitRepository
from src.tools.schemas import ToolContext


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.ctx = ToolContext(repository_id=uuid4(), commit_sha="a" * 40)
        self.retriever = DocumentRetriever(self.ctx)
        self.index = uuid4()
        engine = create_engine(
            "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
        )
        self.addCleanup(engine.dispose)
        # 只创建本测试需要的表，仓库只需查 URL。
        with engine.begin() as conn:
            conn.exec_driver_sql("CREATE TABLE repositories (id CHAR(32) PRIMARY KEY, url TEXT)")
            conn.exec_driver_sql(
                "INSERT INTO repositories VALUES (?,?)",
                (self.ctx.repository_id.hex, "https://github.com/test/example"),
            )
        DocumentIndex.__table__.create(engine)
        DocumentChunkRecord.__table__.create(engine)
        sessions = sessionmaker(engine, expire_on_commit=False)
        self.enterContext(patch("src.database.connection.sync_session_maker", sessions))
        self.addCleanup(_CACHE.clear)
        self.loader = self.enterContext(patch("src.rag.keyword._load_index", wraps=_load_index))
        self.ids = []
        self.files = {}
        self.git_read = self.enterContext(
            patch.object(GitRepository, "read_text", side_effect=AssertionError("检索不应读取 Git"))
        )
        with sessions.begin() as db:
            db.add(
                DocumentIndex(
                    id=self.index,
                    **self.ctx.model_dump(),
                    index_version=INDEX_VERSION,
                    embedding_model="test",
                    embedding_version="test",
                    dimension=1024,
                    collection_name="test",
                    status="READY",
                    is_active=True,
                    chunk_count=3,
                )
            )
            for n, content in enumerate(
                ["Approve a task", "Approve a task", "启动 Docker Compose 服务"]
            ):
                path = f"{n}.md"
                self.ids.append(self.add_chunk(db, path, content).chunk_id)

    def add_chunk(self, db, path, text):
        self.files[path] = text
        chunks, _ = chunk_markdown(self.ctx.repository_id, self.ctx.commit_sha, path, text)
        self.assertEqual(len(chunks), 1)
        chunk = chunks[0]
        row = DocumentChunkRecord(
            index_id=self.index,
            embedding_hash=sha256(f"test\n{chunk.retrieval_text()}".encode()).hexdigest(),
            **chunk.model_dump(exclude={"repository_id", "commit_sha", "index_version"}),
        )
        db.add(row)
        return row

    def digest(self, n):
        return sha256(f"test\n{n}.md\n{self.files[f'{n}.md']}".encode()).hexdigest()

    def test_bm25_uses_built_bodies_and_layouts(self):
        # 第 132 行的注释只在没有起始围栏的续块里，单独解析会误当成标题。
        chunks = []
        for n in (50, 150):
            lines = ["print(42)"] * n
            lines[-20] = "# KEY_SPECIAL"
            text = "```python\n" + "\n".join(lines) + "\n```"
            parts, _ = chunk_markdown(self.ctx.repository_id, self.ctx.commit_sha, f"{n}.md", text)
            self.assertEqual(len(parts), 1 if n == 50 else 2)
            chunks.extend(parts)
        table = "| Name | Value |\n|---|---|\n" + "| Alpha | A |\n" * 150 + "| LAST_ITEM | Z |"
        parts, _ = chunk_markdown(self.ctx.repository_id, self.ctx.commit_sha, "table.md", table)
        self.assertGreater(len(parts), 1)
        chunks.extend(parts)

        # 走真实的写入路径，只有远程服务使用替身。
        with get_sync_db() as db:
            index = db.get(DocumentIndex, self.index)
            index.status = "BUILDING"
        client = Mock(version="test")
        client.embed.side_effect = lambda texts: [[1.0] for _ in texts]
        _write_batch(index, chunks, client, Mock(reuse=Mock(return_value={})))
        with get_sync_db() as db:
            index = db.get(DocumentIndex, self.index)
            index.status = "READY"
            index.chunk_count += len(chunks)

        with patch("src.rag.chunker.PARSER.parse", side_effect=AssertionError("不应重新解析")):
            for state in ("miss", "hit"):
                result = self.retriever.search("KEY_SPECIAL")
                self.assertEqual(result.status, "success")
                self.assertEqual(result.data["cache"]["candidates"], state)
                hits = {m["path"]: m for m in result.data["matches"]}
                self.assertEqual(set(hits), {"50.md", "150.md"})
                for n in (50, 150):
                    hit = hits[f"{n}.md"]
                    self.assertFalse(hit["compressed"])
                    location = hit["selected_ranges"][0]
                    self.assertLessEqual(location["start_line"], n - 18)
                    self.assertGreaterEqual(location["end_line"], n - 18)
                    offset = n - 18 - hit["start_line"]
                    self.assertEqual(hit["content"].splitlines()[offset], "# KEY_SPECIAL")
            result = self.retriever.search("LAST_ITEM")
            self.assertEqual(result.status, "success")
            self.assertIn("| Name | Value |", result.data["context"])
            hit = result.data["matches"][0]
            self.assertFalse(hit["compressed"])
            self.assertEqual(hit["selected_ranges"][0]["end_line"], 153)
            self.assertNotIn("| Name | Value |", hit["content"])
        self.git_read.assert_not_called()

    def test_hot_query_reuses_models_but_rechecks_records(self):
        hits = {self.ids[i]: (0.8, self.digest(i)) for i in (0, 2)}
        with (
            patch("src.rag.retriever.EmbeddingClient") as client,
            patch.object(VectorStore, "search", return_value=hits) as search,
            patch("src.rag.retriever.rerank", return_value=([0.1, 0.9], 17)) as rank,
        ):
            model = client.return_value
            model.version = "test"
            model.embed.return_value = [[1.0] * 1024]
            cold = self.retriever.search("怎样启动？", top_k=1)
            hot = self.retriever.search("怎样启动？", top_k=2, max_tokens=100)
            self.assertEqual(cold.data["model_calls"], {"embedding": 1, "rerank": 1})
            self.assertEqual(hot.data["model_calls"], {"embedding": 0, "rerank": 0})
            self.assertEqual(
                hot.data["cache"], {"candidates": "hit", "embedding": "skipped", "rerank": "hit"}
            )
            self.assertEqual(hot.data["rerank"]["total_tokens"], 0)
            self.assertEqual(len(hot.data["matches"]), 2)
            model.embed.assert_called_once()
            search.assert_called_once()
            rank.assert_called_once()
            # 更换重排模型不应再次召回。更换向量阈值后仍能复用相同的查询向量。
            with patch.dict(os.environ, RERANK_MODEL_NAME="another-model"):
                self.assertEqual(
                    self.retriever.search("怎样启动？").data["cache"]["rerank"], "miss"
                )
            self.assertEqual(rank.call_count, 2)
            with patch.dict(os.environ, RAG_MIN_VECTOR_SCORE="0.4183"):
                self.assertEqual(
                    self.retriever.search("怎样启动？").data["cache"]["embedding"], "hit"
                )
            self.assertEqual(search.call_count, 2)
            with get_sync_db() as db:
                db.get(DocumentChunkRecord, (self.index, self.ids[2])).content = "已损坏"
            invalid = self.retriever.search("怎样启动？")
            self.assertIn("INVALID_EVIDENCE", invalid.data["skipped"])
            self.assertNotIn("Docker", invalid.data["context"])
            self.assertEqual(
                self.retriever.search("怎样启动？").data["cache"]["candidates"], "miss"
            )
            self.git_read.assert_not_called()

    def test_failure_and_empty_are_not_candidate_hits(self):
        hits = {self.ids[2]: (0.8, self.digest(2))}
        with patch(
            "src.rag.retriever._vector_search", side_effect=[httpx.ReadTimeout("slow"), {}, hits]
        ) as search:
            for status in ("partial", "empty", "success"):
                self.assertEqual(self.retriever.search("怎样启动项目？").status, status)
            self.assertEqual(search.call_count, 3)

    def test_dynamic_top_k_only_when_the_first_result_has_the_answer(self):
        with get_sync_db() as db:
            chunk = self.add_chunk(db, "api.md", "POST /tasks")
        hits = {chunk.chunk_id: (0.9, chunk.embedding_hash), self.ids[2]: (0.7, self.digest(2))}
        with (
            patch("src.rag.retriever._vector_search", return_value=hits),
            patch("src.rag.retriever.rerank", return_value=([0.98, 0.46], 12)),
        ):
            single = self.retriever.search("如何调用 /tasks 接口？")
            self.assertTrue(single.data["compression"]["early_stop"])
            self.assertEqual(single.data["context"], "[D1] POST /tasks")
            broad = self.retriever.search("介绍 /tasks 完整流程")
            self.assertFalse(broad.data["compression"]["early_stop"])
            self.assertEqual(len(broad.data["matches"]), 2)

    def test_failed_vector_store_still_reuses_intent(self):
        with (
            patch("src.rag.retriever.EmbeddingClient") as client,
            patch.object(VectorStore, "search", side_effect=[httpx.ConnectError("failed"), {}]),
        ):
            client.return_value.version = "test"
            client.return_value.embed.return_value = [[1.0] * 1024]
            self.assertEqual(self.retriever.search("RabbitMQ 如何启动服务？").status, "partial")
            result = self.retriever.search("Docker 如何启动服务？")
            self.assertEqual(result.data["cache"]["embedding"], "hit")
            client.return_value.embed.assert_called_once()

    def test_compressed_context_repacked_on_hit(self):
        from src.rag.chunker import count_tokens

        text = (
            "# Examples\r\nAvailable templates:\r\n\r\nAlpha:\r\n```sh\r\n"
            + "echo x\r\n" * 40
            + "```\r\n\r\nBeta:\r\n```sh\r\necho y\r\n```"
        )
        with get_sync_db() as db:
            chunk = self.add_chunk(db, "examples.md", text)
        normal = self.retriever.search("Beta", "keyword")
        self.assertEqual(normal.status, "success")
        match = normal.data["matches"][0]
        self.assertTrue(match["compressed"])
        self.assertEqual(match["content"], chunk.content)
        self.assertIn("Available templates", normal.data["context"])
        self.assertNotIn("echo x", normal.data["context"])
        self.assertTrue(match["selected_ranges"][-1]["url"].endswith("#L48-L51"))
        minimal = "[D1] Examples\nBeta:\n```sh\necho y\n```"
        budget = count_tokens(minimal)
        tight = self.retriever.search("Beta", "keyword", max_tokens=budget)
        self.assertEqual(tight.data["cache"]["candidates"], "hit")
        self.assertEqual(tight.data["context"], minimal)
        self.assertEqual(
            tight.data["compression"]["saved_tokens"], match["original_tokens"] - budget
        )
        too_small = self.retriever.search("Beta", "keyword", max_tokens=budget - 1)
        self.assertTrue(too_small.truncated)
        self.assertEqual(too_small.data["context"], "")

    def test_auto_phrase_or_hybrid(self):
        with (
            patch("src.rag.retriever._vector_search", return_value={}) as vector,
            patch("src.rag.retriever.rerank") as rank,
            patch("src.rag.retriever.keyword_index", wraps=keyword_index) as lookup,
        ):
            result = self.retriever.search("Docker Compose")
            self.assertEqual(result.data["route"], "keyword")
            self.assertEqual(result.data["matches"][0]["path"], "2.md")
            vector.assert_not_called()
            for query in ("Compose Docker", "Docker Kubernetes", "如何使用 Docker Compose？"):
                lookup.reset_mock()
                result = self.retriever.search(query)
                self.assertEqual(result.data["route"], "hybrid")
                lookup.assert_called_once_with(self.index)
            self.assertEqual(vector.call_count, 3)
            rank.assert_not_called()

    def test_auto_reranks_before_top_k(self):
        hits = {key: (0.9 - i * 0.1, self.digest(i)) for i, key in enumerate(self.ids)}
        with (
            patch("src.rag.retriever._vector_search", return_value=hits),
            patch("src.rag.retriever.rerank", return_value=([0.1, 0.9], 32)) as rank,
        ):
            query = "怎样启动项目？"
            baseline = self.retriever.search(query, "hybrid", top_k=1)
            self.assertEqual(baseline.data["matches"][0]["path"], "0.md")
            rank.assert_not_called()
            result = self.retriever.search(query, top_k=1)
            self.assertEqual(result.status, "success")
            self.assertEqual(
                rank.call_args.args[:2], (query, [self.files["0.md"], self.files["2.md"]])
            )
            self.assertEqual(result.data["rerank"]["total_tokens"], 32)
            best = result.data["matches"][0]
            self.assertEqual((best["path"], best["rerank_score"]), ("2.md", 0.9))
            self.assertEqual(result.data["context"], "[D1] " + self.files["2.md"])

    def test_rerank_excludes_invalid_records_and_anchors(self):
        hits = {key: (0.9, self.digest(i)) for i, key in enumerate(self.ids)}
        with (
            patch("src.rag.retriever._vector_search", return_value=hits),
            patch("src.rag.retriever.rerank") as rank,
        ):
            result = self.retriever.search("Docker 如何启动服务？")
            self.assertEqual([m["path"] for m in result.data["matches"]], ["2.md"])
            with get_sync_db() as db:
                db.get(DocumentChunkRecord, (self.index, self.ids[2])).layout = [[0, 1, "fence"]]
            result = self.retriever.search("如何启动？")
            self.assertEqual(result.status, "partial")
            self.assertIn("INVALID_EVIDENCE", result.data["skipped"])
            self.assertEqual(result.data["rerank"]["status"], "insufficient_candidates")
            rank.assert_not_called()

    def test_rerank_failure_preserves_rrf(self):
        hits = {self.ids[i]: (0.8, self.digest(i)) for i in (0, 2)}
        with patch("src.rag.retriever._vector_search", return_value=hits):
            baseline = self.retriever.search("操作说明", "hybrid")
            for error in (ValueError(), httpx.ConnectError("fail"), httpx.ReadTimeout("slow")):
                with patch("src.rag.retriever.rerank", side_effect=error):
                    result = self.retriever.search("操作说明")
                    self.assertEqual(result.status, "partial")
                    self.assertEqual(result.data["matches"], baseline.data["matches"])
                    self.assertEqual(result.data["rerank"]["status"], "fallback")
                    self.assertEqual(result.data["context"], baseline.data["context"])

    def test_rerank_deadline_and_budget(self):
        from threading import Event

        release = Event()
        hits = {self.ids[i]: (0.8, self.digest(i)) for i in (0, 2)}
        try:
            with (
                patch("src.rag.retriever._vector_search", return_value=hits),
                patch("src.rag.retriever.RERANK_SECONDS", 0.05),
                patch("src.rag.retriever.rerank", side_effect=lambda *_: release.wait(2)),
            ):
                result = self.retriever.search("操作说明", max_tokens=8)
                self.assertIn("RERANK_TIMEOUT", result.data["skipped"])
                self.assertIn("Approve", result.data["context"])
                self.assertLessEqual(result.data["token_count"], 8)
                self.assertLess(result.latency_ms, 1500)
        finally:
            release.set()

    def test_rerank_limit_and_ties(self):
        from time import perf_counter

        candidates = iter((SimpleNamespace(chunk_id=i), str(i)) for i in range(10))
        data = {
            **self.ctx.model_dump(mode="json"),
            "index_id": str(self.index),
            "rerank": {},
            "timings_ms": {},
            "cache": {},
            "model_calls": {},
        }
        with patch("src.rag.retriever.rerank", return_value=([0.5] * 8, None)) as rank:
            batch, scores = _rerank_candidates("查询", candidates, perf_counter() + 5, data)
        self.assertEqual(len(rank.call_args.args[1]), 8)
        self.assertEqual(len(scores), 8)
        self.assertEqual([c.chunk_id for c, _ in batch], list(range(8)))
        self.assertEqual([c.chunk_id for c, _ in candidates], [8, 9])

    def test_hard_negatives(self):
        with patch("src.rag.retriever._vector_search", return_value={}):
            for q in ("Docker 支付宝支付回调", "Docker Alipay payment callback"):
                self.assertEqual(self.retriever.search(q).status, "empty")

    def test_topic_and_intent(self):
        with patch(
            "src.rag.retriever._vector_search", return_value={self.ids[2]: (0.8, self.digest(2))}
        ) as vector:
            self.assertEqual(self.retriever.search("Docker 如何启动服务？").status, "success")
            self.assertEqual(vector.call_args.args[1], "如何启动服务？")
            self.assertEqual(self.retriever.search("RabbitMQ 如何启动服务？").status, "empty")

    def test_context_budget(self):
        from src.rag.chunker import count_tokens

        result = self.retriever.search("Docker", "keyword", max_tokens=20)
        self.assertIn("Docker", result.data["context"])
        self.assertEqual(count_tokens(result.data["context"]), result.data["token_count"])
        self.assertLessEqual(result.data["token_count"], 20)

    def test_source_links_without_git_repository(self):
        with get_sync_db() as db:
            self.add_chunk(db, "docs/指南 #1.md", "CHECK_SOURCE_LINK")
        with patch.object(GitRepository, "__init__", side_effect=AssertionError("无需创建 Git 仓库")):
            result = self.retriever.search("CHECK_SOURCE_LINK", "keyword")
        hit = result.data["matches"][0]
        url = f"https://github.com/test/example/blob/{self.ctx.commit_sha}/docs/%E6%8C%87%E5%8D%97%20%231.md#L1"
        self.assertEqual(hit["url"], url)
        self.assertEqual(hit["selected_ranges"][0]["url"], url)

    def test_wrong_line(self):
        with get_sync_db() as db:
            row = db.get(DocumentChunkRecord, (self.index, self.ids[2]))
            row.start_line = row.end_line = 999
        result = self.retriever.search("Docker", "keyword")
        self.assertEqual(result.status, "partial")
        self.assertFalse(result.data["matches"])

    def test_keyword_and_budget(self):
        with patch("src.rag.retriever._vector_search") as vector:
            result = self.retriever.search("approve", "keyword")
            self.assertEqual(result.status, "success")
            self.assertEqual(len(result.data["matches"]), 1)
            self.assertIn(self.ctx.commit_sha, result.data["matches"][0]["url"])
            self.assertEqual(self.retriever.search("启动", "keyword").status, "success")
            self.assertEqual(self.retriever.search("支付宝", "keyword").status, "empty")
            limited = self.retriever.search("approve", "keyword", max_tokens=1)
            self.assertTrue(limited.truncated)
            self.assertEqual(limited.status, "partial")
            self.assertEqual(self.loader.call_count, 1)
            vector.assert_not_called()

    def test_hybrid_and_scope(self):
        with patch(
            "src.rag.retriever._vector_search", return_value={self.ids[1]: (0.7, self.digest(1))}
        ):
            best = self.retriever.search("approve").data["matches"][0]
            self.assertEqual(best["channels"], ["bm25", "vector"])
        with patch("src.rag.retriever._vector_search", return_value={uuid4(): (0.9, "bad")}):
            result = self.retriever.search("approve", "vector")
            self.assertEqual(result.status, "partial")
            self.assertEqual(result.data["matches"], [])
        other = DocumentRetriever(self.ctx.model_copy(update={"commit_sha": "b" * 40}))
        self.assertEqual(other.search("approve").error_code, "INDEX_NOT_READY")

    def test_unavailable(self):
        with patch("src.rag.retriever._vector_search", side_effect=httpx.ReadTimeout("timeout")):
            self.assertEqual(self.retriever.search("approve").status, "partial")
            self.assertEqual(self.retriever.search("nothing").status, "partial")
            self.assertEqual(self.retriever.search("approve", "vector").status, "error")

    def test_timeout_keeps_keyword_results(self):
        from threading import Event

        release = Event()
        try:
            with (
                patch("src.rag.retriever.VECTOR_SECONDS", 0.05),
                patch("src.rag.retriever._vector_search", side_effect=lambda *_: release.wait(2)),
            ):
                result = self.retriever.search("approve")
                self.assertEqual(result.status, "partial")
                self.assertIn("VECTOR_TIMEOUT", result.data["skipped"])
                self.assertIn("Approve", result.data["context"])
                self.assertLess(result.latency_ms, 1500)
        finally:
            release.set()

    def test_vector_and_stored_embedding_digests(self):
        with patch("src.rag.retriever._vector_search", return_value={self.ids[2]: (0.9, "stale")}):
            result = self.retriever.search("Docker", "vector")
            self.assertEqual(result.status, "partial")
            self.assertFalse(result.data["matches"])
        with get_sync_db() as db:
            db.get(DocumentChunkRecord, (self.index, self.ids[2])).embedding_hash = "stale"
        result = self.retriever.search("Docker", "keyword")
        self.assertEqual(result.status, "partial")
        self.assertFalse(result.data["context"])

    def test_index_version_and_corrupt_body(self):
        with get_sync_db() as db:
            db.get(DocumentIndex, self.index).index_version = "markdown-v2-cl100k_base"
        self.assertEqual(self.retriever.search("Docker").error_code, "REINDEX_REQUIRED")
        self.loader.assert_not_called()
        with get_sync_db() as db:
            db.get(DocumentIndex, self.index).index_version = INDEX_VERSION
            db.get(DocumentChunkRecord, (self.index, self.ids[2])).body = "Docker 伪造内容"
        result = self.retriever.search("Docker", "keyword")
        self.assertEqual(result.status, "partial")
        self.assertIn("INVALID_EVIDENCE", result.data["skipped"])
        self.assertFalse(result.data["matches"])

    def test_restricted_path_never_reaches_context(self):
        # 即使入库的片段 ID、正文和向量摘要一致，路径限制仍然生效。
        with get_sync_db() as db:
            self.add_chunk(db, ".env/notes.md", "PRIVATE_SETTING")
        result = self.retriever.search("PRIVATE_SETTING")
        self.assertEqual(result.status, "partial")
        self.assertFalse(result.data["context"])
        self.assertFalse(result.data["matches"])

    def test_exact_query_never_substitutes_a_similar_result(self):
        with patch(
            "src.rag.retriever._vector_search", return_value={self.ids[0]: (0.99, self.digest(0))}
        ) as vector:
            self.assertEqual(self.retriever.search("/tasks/refund").status, "empty")
            vector.assert_not_called()
            self.assertEqual(self.retriever.search("/tasks/refund", "vector").status, "empty")

    def test_concurrent_cold_start(self):
        from concurrent.futures import ThreadPoolExecutor

        from src.rag.keyword import keyword_index

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(keyword_index, [self.index] * 8))
        self.assertTrue(all(result is results[0] for result in results))
        self.assertEqual(self.loader.call_count, 1)

    def test_large_index_not_retained(self):
        from src.rag.keyword import keyword_index

        with patch("src.rag.keyword.MAX_POSTINGS", 1):
            self.assertTrue(keyword_index(self.index).search("approve"))
            self.assertNotIn(self.index, _CACHE)

    def test_total_timeout(self):
        from threading import Event

        release = Event()
        try:
            with (
                patch("src.rag.retriever.QUERY_SECONDS", 0.05),
                patch.object(self.retriever, "_search", side_effect=lambda *_: release.wait(2)),
            ):
                result = self.retriever.search("approve")
                self.assertEqual(result.error_code, "TIMEOUT")
                self.assertLess(result.latency_ms, 1500)
        finally:
            release.set()

    def test_store_checks_scope(self):
        index = SimpleNamespace(**self.ctx.model_dump(), id=self.index)
        expected = {
            **self.ctx.model_dump(mode="json"),
            "index_id": str(index.id),
            "chunk_id": str(self.ids[0]),
            "embedding_hash": self.digest(0),
        }
        point = {}

        def handler(request):
            if request.method == "PUT":
                point.update(json.loads(request.content)["points"][0])
                return httpx.Response(200, json={"result": {"status": "completed"}})
            return httpx.Response(200, json={"result": {"points": [point]}})

        with httpx.Client(base_url="http://test", transport=httpx.MockTransport(handler)) as client:
            store = VectorStore(client, "test")
            with get_sync_db() as db:
                row = db.get(DocumentChunkRecord, (index.id, self.ids[0]))
                store.upsert(index, [row], {row.embedding_hash: [1.0]})
            # 检查实际发往 Qdrant 的字段，正文和分块结构只能存入 PostgreSQL。
            self.assertEqual(point["payload"], expected)
            self.assertEqual(point["id"], point_id(index.id, self.ids[0]))
            point["score"] = 0.55
            self.assertEqual(store.search(index, [1.0], 0.6), {})
            self.assertIn(self.ids[0], store.search(index, [1.0], 0.4))
            point["payload"]["commit_sha"] = "b" * 40
            with self.assertRaises(ValueError):
                store.search(index, [1.0], 0.4)


class KeywordTests(unittest.TestCase):
    def test_no_invented_symbols(self):
        index = BM25Index([(1, "a.md", [], "POST /api/v1/tasks/{task_id}/approve resume_workflow")])
        for q in ("/api/v1/tasks/{task_id}/refund", "nonexistent_workflow", "MissingWorkflow"):
            self.assertFalse(index.search(q))
        self.assertTrue(index.search("/api/v1/tasks/{task_id}/approve?"))
        self.assertNotIn("何配", tokenize("如何配置"))
        for name in ("C++", "C#", ".NET", "Node.js", "Redis-Stack", "Python3.13"):
            self.assertIn(name.lower(), tokenize(name))

    def test_identifiers(self):
        terms = tokenize("/api/v1/tasks/{task_id}/approve ToolExecutionResult 人工审批")
        for term in (
            "task_id",
            "task",
            "toolexecutionresult",
            "execution",
            "审批",
            "/api/v1/tasks/{task_id}/approve",
        ):
            self.assertIn(term, terms)
        index = BM25Index([(1, "a", [], "AWAITING_APPROVAL"), (2, "b", [], "approval")])
        self.assertEqual(list(index.search("AWAITING_APPROVAL")), [1])

    def test_rrf(self):
        fused = rrf_fusion({"bm25": {1: 22, 2: 2}, "vector": {2: 0.8, 3: 0.7}})
        self.assertEqual(next(iter(fused)), 2)
        self.assertAlmostEqual(fused[2], 1 / 11 + 1 / 12)

    def test_weak_double_hit(self):
        fused = rrf_fusion(
            {"bm25": dict.fromkeys(range(20), 1), "vector": dict.fromkeys([*range(20, 39), 19], 1)}
        )
        self.assertGreater(fused[20], fused[19])
