"""在 Worker 中运行 python -m scripts.demo_document_processing <仓库UUID> <完整SHA>。"""

import argparse
import json
from uuid import UUID

from src.rag.chunker import MAX_TOKENS, count_tokens
from src.rag.processor import process_documents
from src.repository.code_tools import source_lines
from src.repository.git_provider import GitRepository


def main():
    parser = argparse.ArgumentParser(description="检查固定版本的 Markdown 文档分块")
    parser.add_argument("repository_id", type=UUID)
    parser.add_argument("commit_sha")
    args = parser.parse_args()
    repo = GitRepository(args.repository_id)
    result = process_documents(repo, args.commit_sha)
    print(json.dumps(result.stats, indent=2))
    for item in result.skipped:
        print("跳过", item)
    if not result.chunks:
        raise SystemExit("没有可验证的文档片段")

    # 按文件回查，避免每个片段都重新执行一次 Git 命令。
    path = None
    for chunk in result.chunks:
        if path != chunk.path:
            path = chunk.path
            lines = source_lines(repo.read_text(args.commit_sha, path))
        if chunk.content != "\n".join(lines[chunk.start_line - 1 : chunk.end_line]):
            raise SystemExit(f"原文不一致 {path} L{chunk.start_line}")
        if (
            count_tokens(chunk.retrieval_text()) != chunk.token_count
            or chunk.token_count > MAX_TOKENS
        ):
            raise SystemExit(f"Token 校验失败 {path} L{chunk.start_line}")
    print("原文与 Token 校验通过，首个片段如下")
    print(result.chunks[0].model_dump_json(indent=2))


if __name__ == "__main__":
    main()
