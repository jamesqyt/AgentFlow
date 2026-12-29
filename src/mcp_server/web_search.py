"""公开网页搜索。只接受独立的公开查询，不访问仓库或数据库。"""

import json
import os
from http.client import HTTPException
from typing import Annotated, Literal
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from pydantic import Field, StringConstraints, validate_call

MAX_BYTES = 2 * 1024 * 1024
SearchQuery = Annotated[str, StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=400)]
ResultLimit = Annotated[int, Field(strict=True, ge=1, le=10)]


class SearchError(RuntimeError):
    """只包含可返回给调用方的错误摘要，避免泄露服务商请求地址和密钥。"""


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _fetch(provider: str, key: str, query: str, limit: int) -> list[dict]:
    if provider == "tavily":
        request = Request(
            "https://api.tavily.com/search",
            data=json.dumps({
                "query": query, "max_results": limit, "search_depth": "basic",
                "include_answer": False, "include_raw_content": False,
            }).encode(),
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        )
        field = "results"
    else:
        params = urlencode({"engine": "google", "q": query, "api_key": key})
        request = Request("https://serpapi.com/search.json?" + params)
        field = "organic_results"
    # MCP 客户端读取超时为 30 秒，给备用服务商留出时间。
    with build_opener(_NoRedirect()).open(request, timeout=12) as response:
        raw = response.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("Response too large")
    payload = json.loads(raw)
    if not isinstance(payload, dict) or payload.get("error") or not isinstance(payload.get(field), list):
        raise ValueError("Invalid search response")
    return payload[field]


def _normalize(items: list[dict], limit: int) -> list[dict[str, str]]:
    hits = []
    seen = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        url = item.get("url") or item.get("link")
        if not isinstance(url, str) or len(url) > 2000 or url in seen:
            continue
        try:
            parsed = urlsplit(url)
            if parsed.scheme not in {"https", "http"} or not parsed.hostname or parsed.username:
                continue
        except ValueError:
            continue
        seen.add(url)
        hits.append({
            "url": url,
            "title": str(item.get("title") or "Untitled")[:200],
            "snippet": str(item.get("content") or item.get("snippet") or "")[:1000],
        })
        if len(hits) == limit:
            break
    return hits


@validate_call
def web_search(
    query: SearchQuery,
    max_results: ResultLimit = 5,
    backend: Literal["hybrid", "tavily", "serpapi"] = "hybrid",
) -> dict:
    """优先查 Tavily，未配置、调用失败或无命中时尝试 SerpAPI。"""
    providers = ("tavily", "serpapi") if backend == "hybrid" else (backend,)
    notes = []
    responded = None
    for provider in providers:
        key = os.getenv(f"{provider.upper()}_API_KEY", "").strip()
        if not key:
            notes.append(f"{provider}: unconfigured")
            continue
        try:
            hits = _normalize(_fetch(provider, key, query, max_results), max_results)
        except HTTPError as exc:
            notes.append(f"{provider}: HTTP {exc.code}")
            continue
        except (OSError, HTTPException, ValueError, RecursionError):
            # SerpAPI 的 URL 包含密钥，不能向外传递原始异常。
            notes.append(f"{provider}: request or response error")
            continue
        responded = provider
        if hits:
            break
        notes.append(f"{provider}: no results")
    # 至少一个服务正常返回空列表时，保留“无命中”，避免与全部请求失败混淆。
    if responded is None:
        raise SearchError("公开搜索不可用。" + ", ".join(notes))
    return {
        "provider": responded,
        "source_type": "untrusted_web",
        "results": hits,
        "fallback_notes": notes,
    }
