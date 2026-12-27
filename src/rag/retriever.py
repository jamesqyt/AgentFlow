"""只读检索已发布的索引。一次查询始终使用同一仓库、版本和索引批次。"""

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import chain
from time import perf_counter
from uuid import UUID

import httpx
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from src.database.connection import get_sync_db
from src.database.models import DocumentChunkRecord, Repository
from src.rag import cache
from src.rag.chunker import INDEX_VERSION, count_tokens
from src.rag.compressor import decisive, excerpts
from src.rag.embeddings import DIMENSION, EmbeddingClient
from src.rag.indexer import indexes
from src.rag.keyword import keyword_index, literal_query, short_phrase, split_topic, tokenize
from src.rag.reranker import RERANK_LIMIT, rerank
from src.rag.schemas import DocumentChunk
from src.rag.vector_store import VectorStore
from src.repository.code_tools import CodeTools
from src.repository.git_provider import GitRepository, RestrictedPath, check_path
from src.tools.schemas import ToolContext, ToolExecutionResult

# 百炼 v4 在公开示例文档上的起始阈值。不同模型或语料应单独校准。
MIN_VECTOR_SCORE = 0.40

RRF_K = 10
QUERY_SECONDS = 12
VECTOR_SECONDS = 7
RERANK_SECONDS = 3
# 分开限制查询和向量 I/O 并发。超时后不在请求线程等待执行器退出。
_QUERIES = ThreadPoolExecutor(max_workers=4)
_VECTORS = ThreadPoolExecutor(max_workers=4)
_RERANKS = ThreadPoolExecutor(max_workers=4)


def rrf_fusion(rankings: dict[str, dict[UUID, float]], k: int = RRF_K):     # RRF没有阅读具体的文本来判断相关性，所以需要Rerank模型
    """计算RRF，仅使用不同检索的名次，不使用具体的值。RRF 分数不能作为相关性阈值。"""
    scores = {}
    for ranking in rankings.values():
        for rank, key in enumerate(ranking, 1):
            scores[key] = scores.get(key, 0) + 1 / (k + rank)
    return dict(sorted(scores.items(), key=lambda item: (-item[1], item[0])))


def _remaining(deadline):
    seconds = deadline - perf_counter()
    if seconds <= 0:
        raise TimeoutError
    return seconds


def _digest(value):
    return sha256(json.dumps(value, ensure_ascii=False).encode()).hexdigest()


def _vector_search(index, query, deadline, data):
    client = EmbeddingClient()
    if client.version != index.embedding_version or index.dimension != DIMENSION:
        raise ValueError("Embedding 配置已变更，请重建索引")
    threshold = float(os.getenv("RAG_MIN_VECTOR_SCORE", str(MIN_VECTOR_SCORE)))
    if not 0 <= threshold <= 1:
        raise ValueError("向量阈值应在 0 到 1 之间")

    def embed():
        data["cache"]["embedding"] = "miss"
        data["model_calls"]["embedding"] += 1
        return client.embed([query], query_timeout=min(4, _remaining(deadline)))[0]

    # 向量只由实际送入模型的 intent 决定，可在同仓库的不同提交之间复用。
    key = (index.repository_id, client.version, _digest(query))
    vector, data["cache"]["embedding"] = cache.embeddings.get_or_compute(key, embed, deadline)
    with httpx.Client(
        base_url=os.getenv("QDRANT_URL", "http://qdrant:6333"),
        timeout=min(3, _remaining(deadline)),
        trust_env=False,
    ) as http:
        hits = VectorStore(http, index.collection_name).search(index, vector, threshold)
    return hits


def _redundant(row, selected):
    """ 最终上下文的冗余过滤"""
    for other in selected:
        if row.content_hash == other.content_hash and row.heading_path == other.heading_path:
            # 正文和标题路径都相同，认为存在冗余。
            return True
        if row.path == other.path:
            # 重叠片段的过滤
            overlap = min(row.end_line, other.end_line) - max(row.start_line, other.start_line) + 1
            shorter = min(row.end_line - row.start_line, other.end_line - other.start_line) + 1
            if overlap >= 0.8 * shorter:
                return True
    return False


def _recall(index, query, intent, mode, deadline, data):
    """短技术名先查倒排表，其余混合查询并行召回。补查向量时复用关键词结果。"""
    rankings, hashes = {}, {}
    started = perf_counter()
    keyword_first = mode == "auto" and short_phrase(query)
    if mode != "keyword" and not keyword_first:
        vector_deadline = min(deadline, started + VECTOR_SECONDS)
        future = _VECTORS.submit(_vector_search, index, intent, vector_deadline, data)  # 程序将向量检索任务提交给另外一个线程执行
    if mode != "vector":
        try:
            keywords = keyword_index(index.id)
            rankings["bm25"] = keywords.search(query)
            if keywords.incomplete:
                data["skipped"].append("INVALID_EVIDENCE")
            elif keyword_first and len(rankings["bm25"]) == 1:
                # 一个词的局部命中不够可靠，要求唯一候选中出现完整的短技术短语。
                key = next(iter(rankings["bm25"]))
                with get_sync_db() as db:
                    row = db.get(DocumentChunkRecord, (index.id, key))
                phrase = r"\b" + r"\s+".join(map(re.escape, query.split())) + r"(?!\w)"
                if row and row.body and re.search(
                    phrase, "\n".join([*row.heading_path, row.body]), re.I
                ):
                    mode = "keyword"
        except SQLAlchemyError:
            data["skipped"].append("KEYWORD_UNAVAILABLE")
        data["timings_ms"]["bm25"] = round((perf_counter() - started) * 1000, 2)

    data["route"] = "hybrid" if mode == "auto" else mode

    if mode != "keyword":
        if keyword_first:
            _remaining(deadline)
            vector_deadline = min(deadline, perf_counter() + VECTOR_SECONDS)
            future = _VECTORS.submit(_vector_search, index, intent, vector_deadline, data)
        try:
            hits = future.result(timeout=max(0, vector_deadline - perf_counter()))      # 等待另外一个线程的向量检索结果
            rankings["vector"] = {key: score for key, (score, _) in hits.items()}
            hashes = {key: digest for key, (_, digest) in hits.items()}
        except (TimeoutError, httpx.TimeoutException):
            future.cancel()
            data["skipped"].append("VECTOR_TIMEOUT")
        except (httpx.HTTPError, ValueError, TypeError, KeyError, AttributeError):
            data["skipped"].append("VECTOR_UNAVAILABLE")
        timing = "sequential_recall" if keyword_first else "parallel_recall"
        data["timings_ms"][timing] = round((perf_counter() - started) * 1000, 2)
    return rankings, hashes


def _cached_recall(index, query, intent, mode, deadline, data):
    """只缓存两路原始排名，证据从当前批次的数据库记录中读取。"""
    key = (
        index.repository_id,
        index.commit_sha,
        index.id,
        index.index_version,
        index.embedding_version,
        EmbeddingClient().version,
        index.collection_name,
        _digest(os.getenv("QDRANT_URL")),
        os.getenv("RAG_MIN_VECTOR_SCORE", str(MIN_VECTOR_SCORE)),
        mode,
        _digest((query, intent)),
    )

    def compute():
        rankings, hashes = _recall(index, query, intent, mode, deadline, data)
        return rankings, hashes, data["route"], tuple(data["skipped"])

    def complete(result):
        rankings, _, _, skipped = result
        return not skipped and any(rankings.values())

    result, status = cache.candidates.get_or_compute(key, compute, deadline, cacheable=complete)
    rankings, hashes, data["route"], skipped = result
    data["cache"]["candidates"] = status
    if status == "shared":
        data["skipped"] = list(skipped)
    return rankings, hashes, key


def _verified_chunk(index, row):
    """用建库时的片段标识和摘要验证数据库记录，按需回查 Git 由 read_file 负责。"""
    if row.index_id != index.id or sha256(row.content.encode()).hexdigest() != row.content_hash:
        return None
    try:
        # 取消在线 Git 读取后仍执行与 read_file 相同的路径限制。
        check_path(row.path)
        chunk = DocumentChunk(
            repository_id=index.repository_id,
            commit_sha=index.commit_sha,
            index_version=index.index_version,
            path=row.path,
            heading_path=row.heading_path,
            start_line=row.start_line,
            end_line=row.end_line,
            content=row.content,
            content_hash=row.content_hash,
            prefix=row.prefix,
            body=row.body,
            layout=row.layout,
            token_count=row.token_count,
        )
    except (RestrictedPath, ValidationError):
        return None
    if chunk.chunk_id != row.chunk_id:
        return None
    digest = sha256(f"{index.embedding_version}\n{chunk.retrieval_text()}".encode()).hexdigest()
    return chunk if digest == row.embedding_hash else None


def _verified_candidates(index, rows, scores, anchors, deadline, data):
    """按融合顺序逐个校验。未通过快照、摘要或技术名校验的文本不会送去重排。"""
    for key in scores:
        _remaining(deadline)
        row = rows.get(key)
        chunk = _verified_chunk(index, row) if row else None
        if not chunk:
            data["skipped"].append("INVALID_EVIDENCE")
            continue
        if anchors and not anchors.issubset(tokenize(chunk.retrieval_text() + " " + chunk.path)):
            continue
        # 保留标题、代码语言及续表表头，去掉文件路径。
        yield chunk, chunk.retrieval_text().removeprefix(chunk.path + "\n")


def _rerank_candidates(query, candidates, deadline, data):
    """只重排前 8 条不同的证据。超时或响应损坏时完整保留 RRF 顺序。"""
    batch = []
    seen = set()
    for chunk, text in candidates:
        if text in seen:    # 去重
            continue
        batch.append((chunk, text))
        seen.add(text)
        if len(batch) == RERANK_LIMIT:
            break
    stats = data["rerank"]
    stats["candidates"] = len(batch)
    if len(batch) < 2:
        stats["status"] = "insufficient_candidates"
        return batch, {}

    started = perf_counter()
    # 给最后的证据拼接预留时间，避免重排慢导致整次检索丢失。
    timeout = min(RERANK_SECONDS, deadline - started - 0.5)
    if timeout <= 0:
        data["skipped"].append("RERANK_TIMEOUT")
        stats["status"] = "fallback"
        return batch, {}
    documents = [text for _, text in batch]
    stats["estimated_tokens"] = count_tokens(query) * len(batch) + sum(map(count_tokens, documents))
    # 批次顺序会影响分数到证据的映射，必须将原始问题和有序文本一起计入。
    key = (
        data["repository_id"],
        data["commit_sha"],
        data["index_id"],
        _digest((os.getenv("RERANK_BASE_URL"), os.getenv("RERANK_MODEL_NAME"), query, documents)),
    )
    end = started + timeout

    def compute():
        data["cache"]["rerank"] = "miss"
        data["model_calls"]["rerank"] = 1
        future = _RERANKS.submit(rerank, query, documents, _remaining(end))
        try:
            return future.result(timeout=_remaining(end))
        except TimeoutError:
            future.cancel()
            raise

    try:
        result, status = cache.rerankings.get_or_compute(key, compute, end)
        data["cache"]["rerank"] = status
        scores, tokens = result
        stats.update(status="success", total_tokens=tokens if status == "miss" else 0)
        by_id = {item[0].chunk_id: score for item, score in zip(batch, scores, strict=True)}
        # 同分保留原始顺序。打分只在本批次内比较，不与 RRF 相加。
        batch.sort(key=lambda item: by_id[item[0].chunk_id], reverse=True)
        return batch, by_id
    except (TimeoutError, httpx.TimeoutException):
        data["skipped"].append("RERANK_TIMEOUT")
    except (httpx.HTTPError, ValueError, httpx.InvalidURL, OSError):
        data["skipped"].append("RERANK_UNAVAILABLE")
    finally:
        data["timings_ms"]["rerank"] = round((perf_counter() - started) * 1000, 2)
    stats["status"] = "fallback"
    return batch, {}


class DocumentRetriever:
    def __init__(self, context: ToolContext):
        self.context = context

    def search(self, query: str, mode: str = "auto", top_k: int = 3, max_tokens: int = 1200):
        if (
            not isinstance(query, str)
            or not query.strip()
            or len(query) > 1000
            or mode not in ("auto", "hybrid", "keyword", "vector")
            or type(top_k) is not int
            or not 1 <= top_k <= 20
            or type(max_tokens) is not int
            or not 1 <= max_tokens <= 8192
        ):
            return ToolExecutionResult.failure(
                "search_docs", "INVALID_ARGUMENT", "请检查查询文本、模式和预算"
            )
        start = perf_counter()
        deadline = start + QUERY_SECONDS
        job = _QUERIES.submit(self._search, query.strip(), mode, top_k, max_tokens, deadline)
        try:
            result = job.result(timeout=_remaining(deadline))
        except TimeoutError:
            job.cancel()
            result = ToolExecutionResult.failure("search_docs", "TIMEOUT", "本次检索已超时")
        except SQLAlchemyError:
            result = ToolExecutionResult.failure(
                "search_docs", "UNAVAILABLE", "无法读取文档索引", True
            )
        result.latency_ms = round((perf_counter() - start) * 1000, 2)
        return result

    def _search(self, query, mode, top_k, max_tokens, deadline):
        ctx = self.context
        fail = ToolExecutionResult.failure
        start = perf_counter()
        _remaining(deadline)
        with get_sync_db() as db:
            index = db.scalar(indexes(ctx.repository_id, ctx.commit_sha).filter_by(is_active=True))
            if not index or index.status not in ("READY", "PARTIAL"):
                return fail("search_docs", "INDEX_NOT_READY", "此版本没有已发布的文档索引")
            if index.index_version != INDEX_VERSION:
                return fail("search_docs", "REINDEX_REQUIRED", "分块策略已更新，请重建索引")
            url = db.scalar(select(Repository.url).filter_by(id=ctx.repository_id))
        if not url:
            return fail("search_docs", "NOT_FOUND", "未找到对应仓库")
        data = {
            **ctx.model_dump(mode="json"),
            "index_id": str(index.id),
            "matches": [],
            "context": "",
            "token_count": 0,
            "skipped": [],
            "candidates": {},
            "route": "none",
            "cache": {"embedding": "skipped", "candidates": "skipped", "rerank": "skipped"},
            "model_calls": {"embedding": 0, "rerank": 0},
            "compression": {
                "original_tokens": 0,
                "final_tokens": 0,
                "saved_tokens": 0,
                "compression_ratio": 0.0,
                "compressed_chunks": 0,
                "early_stop": False,
            },
            "rerank": {"status": "skipped", "candidates": 0},
            "timings_ms": {"snapshot": round((perf_counter() - start) * 1000, 2)},
        }
        if index.status == "PARTIAL":
            data["skipped"].append("INCOMPLETE_INDEX")
        if not index.chunk_count:
            return ToolExecutionResult.from_data("search_docs", data)
        _remaining(deadline)
        exact = literal_query(query)
        # 精确符号无需调用语义服务。纯向量对照实验仍执行向量搜索，最后校验字面命中。
        if exact and mode in ("auto", "hybrid"):
            mode = "keyword"
        intent, anchors = split_topic(query)
        if exact:
            anchors = {exact}
        rankings, hashes, cache_key = _cached_recall(index, query, intent, mode, deadline, data)
        if not rankings:
            return fail("search_docs", "RETRIEVAL_FAILED", ", ".join(data["skipped"]))
        data["candidates"] = {name: len(hits) for name, hits in rankings.items()}
        keys = set().union(*rankings.values())
        if not keys:
            return ToolExecutionResult.from_data("search_docs", data)
        _remaining(deadline)
        verify_start = perf_counter()
        with get_sync_db() as db:
            rows = {
                r.chunk_id: r
                for r in db.scalars(
                    select(DocumentChunkRecord).where(
                        DocumentChunkRecord.index_id == index.id,
                        DocumentChunkRecord.chunk_id.in_(keys),
                    )
                )
            }
        # 过滤过期或不一致的向量后再融合，避免污染关键词通道的名次。
        for key, digest in hashes.items():
            if key not in rows or rows[key].embedding_hash != digest:
                rankings["vector"].pop(key)
                data["skipped"].append("INVALID_EVIDENCE")
        repo = GitRepository(ctx.repository_id)
        tools = CodeTools(repo, url, ctx.commit_sha)
        scores = rrf_fusion(rankings)
        candidates = _verified_candidates(index, rows, scores, anchors, deadline, data)
        rerank_scores = {}
        batch = []
        if mode == "auto" and data["route"] == "hybrid":
            batch, rerank_scores = _rerank_candidates(query, candidates, deadline, data)
            # 预算放不下前面的证据或 top_k 大于 8 时，继续取后面的未重排候选。
            candidates = chain(batch, candidates)
        selected, originals = [], []
        stats = data["compression"]
        for row, original in candidates:
            _remaining(deadline)
            key = row.chunk_id
            if _redundant(row, selected):
                continue
            # 只有 context 送给模型。原文、来源和分数单独保留供程序回查。
            label = f"D{len(selected) + 1}"
            prefix = (data["context"] + "\n\n" if selected else "") + f"[{label}] "
            tight = count_tokens(prefix + original) > max_tokens
            for excerpt, selected_lines in excerpts(query, row, original, tight=tight):
                context = prefix + excerpt
                tokens = count_tokens(context)
                if tokens <= max_tokens:
                    ranges = selected_lines
                    break
            else:
                data["truncated"] = True
                continue
            selected.append(row)
            originals.append(f"[{label}] {original}")
            stats["compressed_chunks"] += excerpt != original
            data["context"], data["token_count"] = context, tokens
            data["matches"].append(
                {
                    **tools._location(row.path, row.start_line, row.end_line),
                    "label": label,
                    "chunk_id": str(key),
                    "source_type": "documentation",
                    "heading_path": row.heading_path,
                    "content": row.content,
                    "channels": [ch for ch in rankings if key in rankings[ch]],
                    "bm25_score": rankings.get("bm25", {}).get(key),
                    "vector_score": rankings.get("vector", {}).get(key),
                    "rrf_score": scores[key],
                    "rerank_score": rerank_scores.get(key),
                    "compressed": excerpt != original,
                    "selected_ranges": [tools._location(row.path, a, b) for a, b in ranges],
                    "original_tokens": count_tokens(originals[-1]),
                    "token_count": count_tokens(f"[{label}] {excerpt}"),
                }
            )
            if len(selected) == top_k:
                break
            if (
                len(selected) == 1
                and not data["skipped"]
                and not data.get("truncated")
                and decisive(query, batch, rerank_scores, excerpt)
            ):
                stats["early_stop"] = True
                break
        if "INVALID_EVIDENCE" in data["skipped"] or (not selected and not data.get("truncated")):
            cache.candidates.discard(cache_key)
        # 对比相同证据集合，避免把减少返回条数算成抽取压缩收益。
        before = count_tokens("\n\n".join(originals))
        saved = before - data["token_count"]
        stats.update(
            original_tokens=before,
            final_tokens=data["token_count"],
            saved_tokens=saved,
            compression_ratio=round(saved / before, 4) if before else 0.0,
        )
        data["timings_ms"]["verify_and_pack"] = round(
            (perf_counter() - verify_start) * 1000 - data["timings_ms"].get("rerank", 0), 2
        )
        return ToolExecutionResult.from_data("search_docs", data)
