import json
import os
import unittest
from unittest.mock import patch

from src.agents.tools import get_tool_by_name
from src.agents.web_search import SearchError


@patch.dict(os.environ, {"TAVILY_API_KEY": "test-a", "SERPAPI_API_KEY": "test-b"})
@patch("src.agents.web_search._fetch")
class WebSearchTests(unittest.TestCase):
    def search(self, **kwargs):
        return json.loads(get_tool_by_name("web_search").invoke({"query": "public", **kwargs}))

    def test_tavily_first(self, fetch):
        hit = {"url": "https://example.org", "content": "x" * 2000}
        fetch.return_value = [{"url": "file:///x"}, hit, hit]
        result = self.search()
        fetch.assert_called_once_with("tavily", "test-a", "public", 5)
        self.assertEqual(len(result["results"]), 1)
        self.assertEqual(len(result["results"][0]["snippet"]), 1000)

    def test_fallback(self, fetch):
        for failure in (TimeoutError("test-a"), []):
            fetch.side_effect = [failure, [{"link": "https://example.org", "snippet": "abc"}]]
            result = self.search()
            self.assertEqual(result["provider"], "serpapi")
            self.assertEqual(result["results"][0]["snippet"], "abc")
            self.assertNotIn("test-a", str(result))

    def test_explicit_provider(self, fetch):
        fetch.side_effect = OSError("url?api_key=test-b")
        with self.assertRaises(SearchError) as caught:
            self.search(backend="serpapi")
        self.assertNotIn("test-b", str(caught.exception))
        self.assertEqual(fetch.call_count, 1)

    def test_missing_keys(self, fetch):
        with patch.dict(os.environ, clear=True), self.assertRaises(SearchError):
            self.search()
        fetch.assert_not_called()

    def test_invalid_parameters(self, fetch):
        for args in ({"query": " "}, {"max_results": 11}, {"max_results": True}, {"backend": "x"}):
            with self.assertRaises(ValueError):
                self.search(**args)
        fetch.assert_not_called()

    def test_legacy_string_input(self, fetch):
        fetch.return_value = [{"url": "https://example.org"}]
        data = get_tool_by_name("web_search").invoke("query")
        self.assertEqual(json.loads(data)["provider"], "tavily")


if __name__ == "__main__":
    unittest.main()
