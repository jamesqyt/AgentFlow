"""在 Worker 内检索已发布的仓库文档，不调用生成式模型。"""

import argparse
from uuid import UUID

from src.rag.retriever import DocumentRetriever
from src.tools.schemas import ToolContext


def main():
    parser = argparse.ArgumentParser(description="对比自动路由与关键词、语义、混合检索")
    parser.add_argument("repository_id", type=UUID)
    parser.add_argument("commit_sha")
    parser.add_argument("query")
    parser.add_argument("--mode", choices=["auto", "keyword", "vector", "hybrid"], default="auto")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=1200)
    parser.add_argument("--repeat", type=int, default=1, help="在同一进程内重复查询，观察缓存命中")
    args = parser.parse_args()
    context = ToolContext(repository_id=args.repository_id, commit_sha=args.commit_sha)
    if args.repeat < 1:
        parser.error("--repeat 需要是正整数")
    retriever = DocumentRetriever(context)
    for _ in range(args.repeat):
        result = retriever.search(args.query, args.mode, args.top_k, args.max_tokens)
        print(result.model_dump_json(indent=2, exclude_none=True))
        if result.status == "error":
            raise SystemExit(1)


if __name__ == "__main__":
    main()
