"""离线扫描指定快照。只读取 Git 对象，不依赖 MCP 服务或工作区文件。"""

from src.rag.chunker import chunk_markdown, count_tokens
from src.rag.schemas import ProcessingResult
from src.repository.git_provider import GitRepository, RepositoryError, SourceTooLarge

EXCLUDED = {    # 这些路径下的不读取
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "vendor",
    "__pycache__",
    "dist",
    "build",
    # 历史快照和当前版本的实验材料都不参与文档索引。
    "evals",
    "experiment",
}


def process_documents(repo: GitRepository, commit_sha: str) -> ProcessingResult:
    result = ProcessingResult()     # 设定返回结果
    for path in sorted(repo.source_paths(commit_sha)):  # 仓库内文件排序
        name = path.lower()
        if not name.endswith((".md", ".markdown")):
            continue
        result.files_found += 1
        # 排除无关路径下的文档
        if EXCLUDED.intersection(name.split("/")[:-1]):
            result.skipped.append({"path": path, "reason": "EXCLUDED"})
            continue

        try:
            # 读取原文
            text = repo.read_text(commit_sha, path)
        except RepositoryError as exc:
            reason = "FILE_TOO_LARGE" if isinstance(exc, SourceTooLarge) else "READ_FAILED"
            result.skipped.append({"path": path, "reason": reason})
            continue
        # 处理空文档
        if not text.strip():
            result.skipped.append({"path": path, "reason": "EMPTY"})
            continue
        # 调用真正的分块函数
        result.raw_tokens += count_tokens(text)
        chunks, skipped = chunk_markdown(repo.repository_id, commit_sha, path, text)    # 分块算法
        result.chunks.extend(chunks)
        result.skipped.extend(skipped)
        result.files_processed += bool(chunks)
    return result
