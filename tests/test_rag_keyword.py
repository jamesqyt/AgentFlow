"""中英混合查询的离线回归测试。无需外部模型。"""

import unittest

from src.rag.keyword import BM25Index


class MixedQueryTests(unittest.TestCase):
    def setUp(self):
        self.index = BM25Index(
            [
                (1, "intro.md", [], "Compare Redis vs PostgreSQL for caching"),
                (2, "roles.md", [], "Celery: Async task queue\nRedis: Message broker"),
                (3, "flow.md", [], "Redis: Queue the new task"),
                (4, "jobs.md", ["Job schedulers"], "Run periodic jobs with Quartz"),
                (5, "misc.md", [], "Redis: subtask queue / task queueing"),
            ]
        )

    def test_match_name_and_complete_phrase(self):
        for query in (
            "如何通过 Redis 实现任务调度？",
            "Redis 如何实现任务调度？",
            "如何使用 Redis 和 Celery 处理异步任务？",
            "Redis 的消息代理是如何实现的？",
        ):
            with self.subTest(query=query):
                self.assertEqual(list(self.index.search(query)), [2])
        self.assertEqual(list(self.index.search("如何通过 Quartz 实现任务调度？")), [4])

    def test_partial_matches_are_not_enough(self):
        for query in (
            "Redis 如何配置支付宝支付回调？",  # 只有名字
            "RabbitMQ 如何实现任务调度？",  # 只有短语
            "如何通过 Redis 和 Quartz 实现任务调度？",  # 名字分属不同片段
            "Redis 如何实现消息代理和消息队列？",  # 少一个概念
            "如何实现任务调度？",  # 中文问题沿用原有语义检索
        ):
            with self.subTest(query=query):
                self.assertFalse(self.index.search(query))

    def test_direct_match_takes_priority(self):
        index = BM25Index([(1, "a.md", [], "Tool 任务队列"), (2, "b.md", [], "Tool task queue")])
        self.assertEqual(list(index.search("Tool 任务队列")), [1])

    def test_missing_body_does_not_break_other_records(self):
        index = BM25Index([(1, "a.md", [], None), (2, "b.md", [], "KEY_SPECIAL")])
        self.assertTrue(index.incomplete)
        self.assertEqual(list(index.search("KEY_SPECIAL")), [2])
