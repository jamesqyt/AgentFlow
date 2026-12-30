"""固定文档上的在线评测。每次进程仅运行一种策略，避免不同实验共享模型缓存。"""

import argparse
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from dotenv import dotenv_values

from experiment.retrieval.corpus import context, fixed_documents, load, prepare, questions
from src.rag import compressor, retriever

# 从纯召回逐步加入路由、重排、压缩、动态 Top-K。
MODES = ("keyword", "vector", "hybrid", "route", "rerank", "compress", "auto")


def score(row, result):
    """组内任一等价证据即可，组间独立计分。只按最终可见的证据区间评分。"""
    data = result.data or {}
    matches = data.get("matches", [])
    groups = row["evidence_groups"]
    ranks = []
    for group in groups:
        rank = next(
            (
                i
                for i, match in enumerate(matches, 1)
                if any(
                    path == match["path"] and loc["start_line"] <= start and loc["end_line"] >= end
                    for path, start, end in group
                    for loc in match["selected_ranges"]
                )
            ),
            0,
        )
        ranks.append(rank)
    return {
        "id": row["id"],
        "category": row["category"],
        "status": result.status,
        "issues": data.get("skipped", []) + ([result.error_code] if result.error_code else []),
        "truncated": result.truncated,
        "ranks": ranks,
        "rank": min(filter(bool, ranks), default=0),
        "ms": result.latency_ms,
        "context": data.get("token_count", 0),
        "saved": data.get("compression", {}).get("saved_tokens", 0),
        "early_stop": data.get("compression", {}).get("early_stop", False),
        "calls": data.get("model_calls", {}),
        "cache": data.get("cache", {}),
        "rerank_tokens": data.get("rerank", {}).get("total_tokens"),
        "locations": [
            [m["path"], [[loc["start_line"], loc["end_line"]] for loc in m["selected_ranges"]]]
            for m in matches
        ],
    }


def summary(rows):
    if not rows:
        raise ValueError("没有可评测的题目")
    positive = [r for r in rows if r["ranks"]]
    negative = [r for r in rows if not r["ranks"]]
    n = len(positive)
    latencies = sorted(r["ms"] for r in rows)
    calls = [r["rerank_tokens"] for r in rows if r["calls"].get("rerank")]
    return {
        "n": len(rows),
        "positive": n,
        "negative": len(negative),
        "hit1": sum(r["rank"] == 1 for r in positive),
        "hit3": sum(1 <= r["rank"] <= 3 for r in positive),
        "mrr3": round(sum(1 / r["rank"] for r in positive if 1 <= r["rank"] <= 3) / n, 4)
        if n
        else None,
        "groups": sum(len(r["ranks"]) for r in positive),
        "covered": sum(sum(map(bool, r["ranks"])) for r in positive),
        "complete": sum(all(r["ranks"]) for r in positive),
        "rejected": sum(r["status"] == "empty" for r in negative),
        "partial": sum(r["status"] == "partial" for r in rows),
        "truncated": sum(r["truncated"] for r in rows),
        "errors": sum(r["status"] == "error" for r in rows),
        "p50_ms": latencies[math.ceil(len(rows) * 0.50) - 1],
        "p95_ms": latencies[math.ceil(len(rows) * 0.95) - 1],
        "embedding": sum(r["calls"].get("embedding", 0) for r in rows),
        "rerank": len(calls),
        "rerank_tokens": sum(calls) if None not in calls else None,
        "context": sum(r["context"] for r in rows),
        "saved": sum(r["saved"] for r in rows),
        "early_stop": sum(r["early_stop"] for r in rows),
        "candidate_hits": sum(r["cache"].get("candidates") == "hit" for r in rows),
    }


def write_report(folder, target):
    """只读取本次实验目录中的逐题记录，生成可提交的汇总。"""
    quality, costs, misses = [], [], []
    models = set()
    for path in sorted(folder.glob("*-*-*-*-*.json")):
        run_data = json.loads(path.read_text(encoding="utf8"))
        rows = run_data["results"]
        meta = run_data["summary"]
        models.add((meta["embedding_model"], meta["rerank_model"]))
        s = summary(rows)
        n = s["positive"]
        quality.append(
            f"| {path.stem} | {s['hit1']}/{n} | {s['hit3']}/{n} | {s['mrr3']} | "
            f"{s['covered']}/{s['groups']} | {s['complete']}/{n} | "
            f"{s['rejected']}/{s['negative']} | {s['partial']} | {s['truncated']} | {s['errors']} |"
        )
        costs.append(
            f"| {path.stem} | {s['p50_ms']} | {s['p95_ms']} | {meta['seconds']} | "
            f"{s['embedding']} | {s['rerank']} | {s['rerank_tokens']} | {s['context']} | "
            f"{s['saved']} | {s['early_stop']} | {s['candidate_hits']} |"
        )
        if meta["mode"] == "auto" and meta["round"] == 1:
            failed = [
                r["id"]
                for r in rows
                if (not all(r["ranks"]) if r["ranks"] else r["status"] != "empty")
            ]
            if failed:
                misses.append(f"- {path.stem}　" + "、".join(failed))
    if len(models) != 1:
        raise ValueError("请使用仅含一组模型配置的实验目录")
    embedding, rerank = models.pop()
    lines = [
        "# 04-D5 文档检索评测",
        "",
        f"模型为 `{embedding}` 和 `{rerank}`。实验名依次记录题集、策略、Token 预算、并发数和轮次。",
        "详见[复测说明](README.md)和[快照清单](repositories.json)。",
        "",
        "## 证据质量",
        "",
        "Hit 和 MRR 取首个命中任意证据组的排名。完整命中要求找齐所有组。拒答仅计无答案题返回 empty。",
        "截断计入 partial，两列可能重叠。",
        "",
        "| 实验 | Hit@1 | Hit@3 | MRR@3 | 证据组 | 完整命中 | 正确拒答 | partial | 截断 | 错误 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *quality,
        "",
        "## 延迟与用量",
        "",
        "延迟单位为毫秒，整轮耗时单位为秒。查询向量、重排按请求次数统计。节省量按相同证据压缩前后计算。",
        "",
        "| 实验 | P50 | P95 | 耗时 | 查询向量 | 重排 | 重排 Token | 上下文 Token | 节省 Token | 早停 | 候选缓存命中 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *costs,
        "",
        "## auto 首轮缺少证据或未正确拒答的题目",
        "",
        *(misses or ["无"]),
        "",
    ]
    target.write_text("\n".join(lines), encoding="utf8")


@contextmanager
def experiment(mode):
    """仅在独立评测进程内做消融。整轮共用同一组替换，退出时自动还原。"""
    with ExitStack() as stack:
        if mode == "hybrid":
            # 精确标识符通常只查关键词。对照组强制双路召回，保留原有字面校验。
            recall = retriever._cached_recall

            def hybrid(index, query, intent, mode, deadline, data):
                return recall(index, query, intent, "hybrid", deadline, data)

            stack.enter_context(patch.object(retriever, "_cached_recall", hybrid))
        if mode == "route":
            # 不消耗候选迭代器，后续仍按原始融合顺序读取。
            stack.enter_context(patch.object(retriever, "_rerank_candidates", lambda *_: ([], {})))
        if mode not in ("compress", "auto"):
            # 不抽取局部片段，沿用原有完整正文和行号计算。
            stack.enter_context(patch.object(compressor, "_choose", lambda *_: set()))
        if mode != "auto":
            stack.enter_context(patch.object(retriever, "decisive", lambda *_: False))
        yield mode if mode in ("keyword", "vector", "hybrid") else "auto"


def run(args, rows):
    def execute(row):
        searcher = retriever.DocumentRetriever(context(row["repository"]))
        return score(row, searcher.search(row["question"], mode, max_tokens=args.budget))

    args.output.mkdir(parents=True, exist_ok=True)
    with experiment(args.mode) as mode, ThreadPoolExecutor(max_workers=args.workers) as pool:
        for turn in range(1, args.repeat + 1):
            start = perf_counter()
            results = list(pool.map(execute, rows))
            report = {
                "dataset": args.dataset,
                "mode": args.mode,
                "round": turn,
                "budget": args.budget,
                "workers": args.workers,
                "seconds": round(perf_counter() - start, 2),
                "embedding_model": os.getenv("EMBED_MODEL_NAME", "text-embedding-v4"),
                "rerank_model": os.getenv("RERANK_MODEL_NAME"),
                **summary(results),
            }
            print(json.dumps(report), flush=True)
            name = f"{args.dataset}-{args.mode}-{args.budget}-{args.workers}-{turn}"
            (args.output / (name + ".json")).write_text(
                json.dumps({"summary": report, "results": results}, ensure_ascii=False, indent=2)
                + "\n",
                encoding="utf8",
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", type=Path, default=Path(".venv/d5/docs"))
    parser.add_argument("--output", type=Path, default=Path(".venv/d5/results"))
    parser.add_argument("--dataset", choices=["dev", "holdout"], default="dev")
    parser.add_argument("--mode", choices=MODES, default="auto")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--budget", type=int, default=1200)
    parser.add_argument("--repeat", type=int, default=1)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--validate", action="store_true")
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.report:
        write_report(args.output, args.report)
        return
    if not 1 <= args.budget <= 8192 or args.repeat < 1:
        parser.error("预算或重复次数不合法")
    docs = load(args.docs)
    sets = questions(docs)
    if args.validate:
        print({name: len(rows) for name, rows in sets.items()})
        return
    from src.database.connection import sync_engine

    if sync_engine.url.database != "agentflow_eval" or not os.getenv("QDRANT_URL"):
        parser.error("请使用独立的 agentflow_eval 数据库和评测 QDRANT_URL")
    # 仅补充模型配置，避免误用 .env 中的业务数据库。
    for key, value in dotenv_values(".env").items():
        if value and key.startswith(("EMBED_", "RERANK_", "RAG_MIN_VECTOR_SCORE")):
            os.environ.setdefault(key, value.strip())
    with fixed_documents(docs):
        if args.prepare:
            prepare(docs)
        else:
            run(args, sets[args.dataset])


if __name__ == "__main__":
    main()
