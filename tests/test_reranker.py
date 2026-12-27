"""离线验证重排接口，不读取本地密钥。"""

import os
import unittest
from unittest.mock import patch

import httpx

from src.rag.reranker import rerank


@patch.dict(
    os.environ,
    {
        "RERANK_API_KEY": "test",
        "RERANK_MODEL_NAME": "qwen3.7-text-rerank",
        "RERANK_BASE_URL": "https://test.cn-beijing.maas.aliyuncs.com/compatible-api/v1/reranks",
    },
)
class RerankTests(unittest.TestCase):
    def request(self, rows):
        response = httpx.Response(200, request=httpx.Request("POST", "https://example.org"))
        body = {"results": rows, "usage": {"total_tokens": 27}}
        with (
            patch.object(httpx.Client, "post", return_value=response) as post,
            patch.object(response, "json", return_value=body),
        ):
            result = rerank("怎样提交任务？", ["Approve", "Create"], 1)
            post.assert_called_once()
            return result, post.call_args

    def test_order_and_payload(self):
        result, call = self.request(
            [{"index": 1, "relevance_score": 0.95}, {"index": 0, "relevance_score": 0.2}]
        )
        self.assertEqual(result, ([0.2, 0.95], 27))
        self.assertEqual(
            call.args[0], "https://test.cn-beijing.maas.aliyuncs.com/compatible-api/v1/reranks"
        )
        self.assertEqual(
            call.kwargs["json"],
            {
                "model": "qwen3.7-text-rerank",
                "query": "怎样提交任务？",
                "documents": ["Approve", "Create"],
                "top_n": 2,
                "return_documents": False,
            },
        )

    def test_custom_endpoint_is_used_as_configured(self):
        os.environ.update(RERANK_BASE_URL="https://example.org/v2/rerank", RERANK_MODEL_NAME="new")
        _, call = self.request([{"index": i, "relevance_score": 0.5} for i in range(2)])
        self.assertEqual(call.args[0], "https://example.org/v2/rerank")
        self.assertEqual(call.kwargs["json"]["model"], "new")

    def test_invalid_response(self):
        row = {"index": 0, "relevance_score": 0.8}
        for rows in (
            None,
            [row],
            [row, row],
            [row, None],
            [row, {"index": 2, "relevance_score": 0.2}],
            [row, {"index": True, "relevance_score": 0.2}],
            [row, {"index": 1, "relevance_score": float("nan")}],
            [row, {"index": 1, "relevance_score": True}],
        ):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.request(rows)

    def test_missing_key_and_batch_limit(self):
        with patch.object(httpx.Client, "post") as post:
            with self.assertRaises(ValueError):
                rerank("问题", ["文档"] * 9, 1)
            os.environ.pop("RERANK_API_KEY")
            with self.assertRaises(ValueError):
                rerank("问题", ["甲", "乙"], 1)
            post.assert_not_called()
