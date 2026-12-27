"""技术文档 BM25。每个索引只构建一次倒排表，查询只遍历命中词项。"""

import math
import re
from collections import Counter, OrderedDict, defaultdict
from heapq import nlargest
from threading import Lock
from uuid import UUID

from sqlalchemy import select

from src.database.connection import get_sync_db
from src.database.models import DocumentChunkRecord

WORDS = re.compile(
    r"/[a-zA-Z0-9_{}/.-]+|[cC](?:\+\+|#)|\.[nN][eE][tT]\b|"
    r"[a-zA-Z0-9_]+(?:[.-][a-zA-Z0-9_]+)*|[一-鿿]+"
)
CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
STOP = {
    "a",
    "an",
    "the",
    "how",
    "to",
    "of",
    "in",
    "is",
    "for",
    "and",
    "or",
    "on",
    "do",
    "i",
    "can",
    "with",
    "by",
    "this",
    "are",
    "what",
}
FILLER = re.compile("如何|怎么|怎样|进行|请问|使用")
# 只补充少量含义明确的技术短语。单独出现 task 和 queue 可能只是两行无关的流程图。
TECH_PHRASES = {
    "任务调度": re.compile(r"\b(?:task|job)[ -]+(?:scheduling|schedulers?|queues?)\b", re.I),
    "任务队列": re.compile(r"\b(?:task|job)[ -]+queues?\b", re.I),
    "异步任务": re.compile(r"\basync(?:hronous)?[ -]+tasks?\b", re.I),
    "消息代理": re.compile(r"\bmessage[ -]+brokers?\b", re.I),
    "消息队列": re.compile(r"\bmessage[ -]+queues?\b", re.I),
}
# 分片锁限制并发冷启动，避免每个历史索引永久占用一把锁。
_LOCKS = [Lock() for _ in range(16)]


def _terms(text):
    """ 中文分词"""
    for word in WORDS.findall(FILLER.sub(" ", text)):
        if "一" <= word[0] <= "鿿":
            for i in range(max(1, len(word) - 1)):
                yield word[i : i + 2]
        elif word.lower() not in STOP and word.strip("_/.-"):
            yield word


def tokenize(text: str) -> list[str]:
    """技术标识符拆分。索引保留完整名称，拆分词仅用于支持局部搜索（驼峰+下划线）。"""
    terms = []
    for word in _terms(text):
        parts = [word.lower()]
        if word.lower() not in {"c++", "c#", ".net"}:
            for name in re.findall(r"[a-zA-Z0-9_]+", word):
                parts.append(name.lower())
                for part in name.split("_"):
                    parts.extend(piece.lower() for piece in CAMEL.split(part))
        terms.extend(t for t in dict.fromkeys(parts) if t and t not in STOP)
    return terms


def literal_query(query):
    """
    精确标识符检索:
        负责判断用户输入是否为一个完整的技术标识符。
    """
    text = query.strip().rstrip("?？。!！").strip().strip("`")
    if WORDS.fullmatch(text) and (
        text.startswith("/") or "_" in text or CAMEL.search(text) or any(c in text for c in ".+#-")
    ):
        return text.lower()
    return None


def short_phrase(query: str) -> bool:
    """仅对 Docker Compose 这类简短技术名尝试关键词优先，问句直接并行召回。"""
    words = query.split()
    return (
        2 <= len(words) <= 3
        and all(re.fullmatch(r"[A-Z][a-zA-Z0-9.+#_-]*", word) for word in words)
        and all(word.lower() not in STOP for word in words)
        and words[0].lower() not in {"why", "when", "where", "which", "explain", "compare"}
    )


def split_topic(query: str):
    """
    技术名与查询意图分离：技术名开头的长中文问题：技术名做字面约束，具体诉求做语义检索。
    目前是基于规则实现的，只有满足特定格式才会触发拆分
    """
    if not re.match(r"^[A-Za-z][\w.+#-]*\s+[一-鿿]", query, re.ASCII):
        return query, set()
    intent = re.sub(r"[A-Za-z][a-zA-Z0-9_.+#-]*", "", query)
    intent = re.sub(r"\s+", "", intent)
    if len(re.findall("[一-鿿]", intent)) < 6:
        return query, set()
    anchors = {word.lower() for word in _terms(query) if word[0].isascii()}
    return intent, anchors


class BM25Index:
    def __init__(self, rows):
        self.postings = defaultdict(dict)   # 保存倒排索引
        self.phrases = {name: set() for name in TECH_PHRASES}
        self.lengths = {}   # 文档片段的加权长度。
        self.incomplete = False
        for key, path, headings, body in rows:
            # 旧表补列后字段允许为空。遇到异常记录时保留其余可用片段。
            if (
                not body
                or not isinstance(headings, list)
                or not all(isinstance(h, str) for h in headings)
            ):
                self.incomplete = True
                continue
            # 续块可能没有起始围栏。复用整篇解析时的正文，保留代码中的 # 注释。
            counts = Counter(tokenize(body))
            # 不同位置出现的关键词设置了不同的权重
            for field, weight in ((path, 1.5), (" ".join(headings), 2.0)):
                for term in tokenize(field):
                    counts[term] += weight
            self.lengths[key] = sum(counts.values())
            # 构建倒排索引
            for term, count in counts.items():
                self.postings[term][key] = count
            # 与普通词项同时建索引，查询时不扫描原文，也不影响词频和文档长度。
            text = "\n".join([*headings, body])
            for name, pattern in TECH_PHRASES.items():
                if pattern.search(text):
                    self.phrases[name].add(key)

        self.size = sum(len(hits) for hits in self.postings.values())
        self.size += sum(len(hits) for hits in self.phrases.values())
        self.average = sum(self.lengths.values()) / max(1, len(self.lengths)) or 1

    def search(self, query: str, limit: int = 20) -> dict[UUID, float]:
        """ 执行 BM25 搜索"""
        scores = defaultdict(float)
        coverage = defaultdict(float)
        total = 0.0
        # 查询按原始词项计覆盖率，不能把一个不存在的符号拆成多个公共词来凑分。
        exact = literal_query(query)
        terms = [exact] if exact else dict.fromkeys(t.lower() for t in _terms(query))
        k1, b = 1.5, 0.75
        # BM25 公式的实现
        for term in terms:
            hits = self.postings.get(term, {})
            idf = math.log(1 + (len(self.lengths) - len(hits) + 0.5) / (len(hits) + 0.5))
            total += idf
            for key, tf in hits.items():
                norm = 1 - b + b * self.lengths[key] / self.average
                scores[key] += idf * tf * (k1 + 1) / (tf + k1 * norm)
                coverage[key] += idf
        # 未知词也在分母内。仅当常规召回为空，才为中英混合问题补查英文短语。
        candidates = [k for k in scores if coverage[k] >= 0.5 * total]
        if scores and not candidates and not exact:
            names = [self.postings.get(t, ()) for t in terms if t.isascii()]
            phrases = [hits for name, hits in self.phrases.items() if name in query]
            if names and phrases:
                # 所有技术名和对应短语必须出现在同一片段，避免仅凭一个常用词召回。
                required = names + phrases
                smallest = min(required, key=len)
                candidates = [k for k in smallest if all(k in hits for hits in required)]
        return {k: scores[k] for k in nlargest(limit, candidates, key=lambda k: (scores[k], k))}


# 同时限制批次数和倒排记录总量，避免大仓库长期挤占内存。
_CACHE = OrderedDict()
_CACHE_LOCK = Lock()
MAX_POSTINGS = 300_000


def keyword_index(index_id: UUID) -> BM25Index:
    with _LOCKS[hash(index_id) % len(_LOCKS)]:
        with _CACHE_LOCK:
            if index_id in _CACHE:
                _CACHE.move_to_end(index_id)
                return _CACHE[index_id]
        result = _load_index(index_id)
        if result.size <= MAX_POSTINGS:
            with _CACHE_LOCK:
                _CACHE[index_id] = result
                while len(_CACHE) > 8 or sum(i.size for i in _CACHE.values()) > MAX_POSTINGS:
                    _CACHE.popitem(last=False)
        return result


def _load_index(index_id: UUID) -> BM25Index:
    row = DocumentChunkRecord
    with get_sync_db() as db:
        rows = db.execute(
            select(row.chunk_id, row.path, row.heading_path, row.body)
            .where(row.index_id == index_id)
            .execution_options(yield_per=256)
        )
        return BM25Index(rows)
