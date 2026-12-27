"""缓存与并发复用只在同一进程内生效。测试不调用外部服务。"""

import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

from src.rag.cache import QueryCache
from src.rag.embeddings import EmbeddingClient
from src.rag.retriever import _rerank_candidates, _vector_search


class CacheTests(unittest.TestCase):
    def test_embedding_scope(self):
        from src.rag.vector_store import VectorStore

        index = SimpleNamespace(
            repository_id=uuid4(),
            commit_sha="a" * 40,
            dimension=1024,
            embedding_version=EmbeddingClient().version,
            collection_name="test",
        )
        data = {"cache": {}, "model_calls": {"embedding": 0}}
        with (
            patch.object(EmbeddingClient, "embed", return_value=[[1.0] * 1024]) as embed,
            patch.object(VectorStore, "search", return_value={}),
        ):
            _vector_search(index, "问题", perf_counter() + 3, data)
            index.commit_sha = "b" * 40
            _vector_search(index, "问题", perf_counter() + 3, data)
            self.assertEqual(data["cache"]["embedding"], "hit")
            index.repository_id = uuid4()
            _vector_search(index, "问题", perf_counter() + 3, data)
            self.assertEqual(data["cache"]["embedding"], "miss")
            self.assertEqual(embed.call_count, 2)

    def test_reranker_batch_order_and_scope(self):
        data = {
            "cache": {},
            "model_calls": {},
            "rerank": {},
            "timings_ms": {},
            "repository_id": str(uuid4()),
            "commit_sha": "a" * 40,
            "index_id": str(uuid4()),
        }
        batch = [(SimpleNamespace(chunk_id=i), text) for i, text in enumerate(["Alpha", "Beta"])]
        with patch("src.rag.retriever.rerank", return_value=([0.2, 0.8], 10)) as rank:
            for items in (batch, batch, batch[::-1]):
                ordered, _ = _rerank_candidates("问题", iter(items), perf_counter() + 5, data)
                self.assertEqual(ordered[0], items[1])
            self.assertEqual(rank.call_count, 2)
            data["commit_sha"] = "b" * 40
            _rerank_candidates("问题", iter(batch), perf_counter() + 5, data)
            self.assertEqual(rank.call_count, 3)

    def test_ttl_lru_and_copies(self):
        cache = QueryCache(2, 10)
        compute = Mock(side_effect=lambda: {"hits": [1]})
        with patch("src.rag.cache.perf_counter", return_value=0) as clock:
            first, state = cache.get_or_compute("a", compute, 100)
            self.assertEqual(state, "miss")
            first["hits"].clear()
            cache.get_or_compute("b", compute, 100)
            clock.return_value = 8
            self.assertEqual(cache.get_or_compute("a", compute, 100), ({"hits": [1]}, "hit"))
            cache.get_or_compute("c", compute, 100)
            self.assertEqual(cache.get_or_compute("b", compute, 100)[1], "miss")
            clock.return_value = 18
            self.assertEqual(cache.get_or_compute("c", compute, 100)[1], "miss")
            self.assertEqual(compute.call_count, 5)

    def test_expired_recent_hit_is_evicted_before_live_lru(self):
        cache = QueryCache(2, 10)
        with patch("src.rag.cache.perf_counter", return_value=0) as clock:
            cache.get_or_compute("a", lambda: 1, 100)
            clock.return_value = 5
            cache.get_or_compute("b", lambda: 2, 100)
            clock.return_value = 9
            self.assertEqual(cache.get_or_compute("a", self.fail, 100), (1, "hit"))

            # 命中 A 只改变访问顺序，写入 C 时 A 已经过期，B 仍然有效。
            clock.return_value = 11
            cache.get_or_compute("c", lambda: 3, 100)
            self.assertEqual(cache.get_or_compute("b", self.fail, 100), (2, "hit"))
            self.assertEqual(cache.get_or_compute("c", self.fail, 100), (3, "hit"))
            self.assertEqual(cache.get_or_compute("a", lambda: 4, 100), (4, "miss"))

    def test_no_negative_or_expired_writes(self):
        cache = QueryCache(2, 30)
        compute = Mock(side_effect=[ValueError("failed"), [], [1]])
        end = perf_counter() + 5
        with self.assertRaises(ValueError):
            cache.get_or_compute("a", compute, end)
        self.assertEqual(cache.get_or_compute("a", compute, end)[0], [])
        self.assertEqual(cache.get_or_compute("a", compute, end)[0], [1])
        cache.discard("a")
        with (
            patch("src.rag.cache.perf_counter", side_effect=[0, 6]),
            self.assertRaises(TimeoutError),
        ):
            cache.get_or_compute("a", lambda: [2], 5)
        self.assertEqual(cache.get_or_compute("a", lambda: [3], end), ([3], "miss"))

    def test_waiter_timeout_does_not_cancel_owner_or_block_other_keys(self):
        cache = QueryCache(2, 30)
        started, release = Event(), Event()

        def slow():
            started.set()
            self.assertTrue(release.wait(3))
            return "done"

        end = perf_counter() + 5
        with ThreadPoolExecutor(max_workers=2) as pool:
            owner = pool.submit(cache.get_or_compute, "a", slow, end)
            try:
                self.assertTrue(started.wait(1))
                with self.assertRaises(TimeoutError):
                    cache.get_or_compute("a", self.fail, perf_counter() + 0.03)
                self.assertEqual(cache.get_or_compute("b", lambda: 2, end), (2, "miss"))
            finally:
                release.set()
            self.assertEqual(owner.result(), ("done", "miss"))
            self.assertEqual(cache.get_or_compute("a", self.fail, end), ("done", "hit"))

    def test_ten_requests_share_one_result(self):
        cache = QueryCache(8, 60)
        start = Barrier(10)
        end = perf_counter() + 5
        # 所有等待者进入 Future.result 后才允许首次计算完成，不依赖 sleep。
        waiting = Barrier(10)
        from concurrent.futures import Future

        class SharedFuture(Future):
            def result(self, timeout=None):
                waiting.wait(3)
                return super().result(timeout)

        def work():
            waiting.wait(3)
            return [1]

        def request(_):
            start.wait(3)
            return cache.get_or_compute("a", work, end)

        with (
            patch("src.rag.cache.Future", SharedFuture),
            ThreadPoolExecutor(max_workers=10) as pool,
        ):
            results = list(pool.map(request, range(10)))
        self.assertEqual(sum(state == "shared" for _, state in results), 9)
        self.assertEqual(len({id(value) for value, _ in results}), 10)
