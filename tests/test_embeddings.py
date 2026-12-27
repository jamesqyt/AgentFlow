"""用模拟响应验证服务端乱序、缺失和非法数值，不读取真实 API Key。"""

import os
import unittest
from unittest.mock import patch

import httpx

from src.rag.embeddings import DIMENSION, EmbeddingClient


@patch.dict(os.environ, EMBED_API_KEY="test", EMBED_BASE_URL="https://example.org/v1")
class EmbeddingTests(unittest.TestCase):
    def embed(self, rows):
        response = httpx.Response(200, request=httpx.Request("POST", "https://example.org"))
        with (
            patch("src.rag.embeddings.request", return_value=response),
            patch.object(response, "json", return_value={"data": rows}),
        ):
            return EmbeddingClient().embed(["甲", "乙"])

    def test_order(self):
        vectors = self.embed(
            [
                {"index": 1, "embedding": [1.0] * DIMENSION},
                {"index": 0, "embedding": [2.0] * DIMENSION},
            ]
        )
        self.assertEqual([v[0] for v in vectors], [2, 1])

    def test_bad_response(self):
        one = {"index": 0, "embedding": [1.0] * DIMENSION}
        for rows in ([one], [one, one], [one, {"index": 2, "embedding": one["embedding"]}]):
            with self.assertRaises(ValueError):
                self.embed(rows)
        for vector in ([1], [0] * DIMENSION, [float("nan")] * DIMENSION, [True] * DIMENSION):
            with self.assertRaises(ValueError):
                self.embed([one, {"index": 1, "embedding": vector}])

    def test_batch_limit(self):
        with self.assertRaises(ValueError):
            EmbeddingClient().embed(["text"] * 11)

    def test_online_does_not_retry(self):
        with patch.object(httpx.Client, "request", side_effect=httpx.ReadTimeout("slow")) as send:
            with self.assertRaises(httpx.ReadTimeout):
                EmbeddingClient().embed(["query"], query_timeout=0.2)
            send.assert_called_once()
