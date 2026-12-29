import json
import os
import unittest
from unittest.mock import patch

from src.mcp_server import server
from src.mcp_server.web_search import SearchError, web_search


@patch.dict(os.environ, {"TAVILY_API_KEY": "test-a", "SERPAPI_API_KEY": "test-b"})
@patch("src.mcp_server.web_search._fetch")
class WebSearchTests(unittest.IsolatedAsyncioTestCase):
    def test_tavily_first(self, fetch):
        hit = {"url": "https://example.org", "content": "x" * 2000}
        fetch.return_value = [{"url": "file:///x"}, hit, hit]
        result = web_search(" public ")
        fetch.assert_called_once_with("tavily", "test-a", "public", 5)
        self.assertEqual(result["source_type"], "untrusted_web")
        self.assertEqual(result["provider"], "tavily")
        self.assertEqual(len(result["results"]), 1)
        self.assertEqual(len(result["results"][0]["snippet"]), 1000)

    def test_fallback(self, fetch):
        for failure in (TimeoutError("test-a"), []):
            fetch.side_effect = [failure, [{"link": "https://example.org", "snippet": "abc"}]]
            result = web_search("public")
            self.assertEqual(result["provider"], "serpapi")
            self.assertEqual(result["results"][0]["snippet"], "abc")
            self.assertNotIn("test-a", str(result))

    def test_explicit_provider(self, fetch):
        fetch.side_effect = OSError("url?api_key=test-b")
        with self.assertRaises(SearchError) as caught:
            web_search("public", backend="serpapi")
        self.assertNotIn("test-b", str(caught.exception))
        self.assertEqual(fetch.call_count, 1)

    def test_missing_keys(self, fetch):
        with patch.dict(os.environ, clear=True), self.assertRaises(SearchError):
            web_search("public")
        fetch.assert_not_called()

    def test_invalid_parameters(self, fetch):
        for args in (
            {"query": " "},
            {"query": "a" * 401},
            {"max_results": 11},
            {"max_results": True},
            {"backend": "x"},
        ):
            with self.assertRaises(ValueError):
                web_search(**{"query": "public", **args})
        fetch.assert_not_called()

    async def test_search_without_repository(self, fetch):
        fetch.return_value = [{"url": "https://example.org"}, {"url": "https://example.com"}]
        with patch.object(server, "get_repository_url") as repository:
            response = await server.web_search("public", max_results=1)
        repository.assert_not_called()
        self.assertFalse(response.isError)
        result = response.structuredContent
        self.assertEqual(result, json.loads(response.content[0].text))
        self.assertEqual(result["status"], "success")
        self.assertEqual(len(result["data"]["results"]), 1)

    async def test_no_hits_and_failure(self, fetch):
        # 首家正常返回但没命中，第二家故障，仍应保留首家空结果。
        fetch.side_effect = [[], TimeoutError()]
        response = await server.web_search("public")
        self.assertFalse(response.isError)
        self.assertEqual(response.structuredContent["status"], "empty")
        self.assertEqual(response.structuredContent["data"]["provider"], "tavily")
        self.assertEqual(response.structuredContent["data"]["results"], [])

        fetch.side_effect = OSError("secret test-a test-b")
        response = await server.web_search("public")
        self.assertTrue(response.isError)
        self.assertEqual(response.structuredContent["error_code"], "WEB_SEARCH_FAILED")
        self.assertNotIn("test-a", str(response))
        self.assertNotIn("test-b", str(response))


if __name__ == "__main__":
    unittest.main()
