"""只加载清单中的公开 Markdown。校验文件摘要、题目划分与原文证据。"""

import json
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
from uuid import NAMESPACE_URL, uuid4, uuid5

import httpx

from src.rag.chunker import chunk_markdown
from src.repository.code_tools import source_lines
from src.repository.git_provider import SHA, GitRepository, canonical_url, check_path
from src.tools.schemas import ToolContext

ROOT = Path(__file__).parent
REPOS = json.loads((ROOT / "repositories.json").read_text(encoding="utf8"))


def context(name):
    repo = REPOS[name]
    url = canonical_url("https://github.com/" + repo["repo"])
    return ToolContext(repository_id=uuid5(NAMESPACE_URL, "eval:" + url), commit_sha=repo["sha"])


def load(folder):
    """固定 SHA 和 SHA-256，缓存的是公开语料文件，不保存模型输出。"""
    docs = {}
    for name, repo in REPOS.items():
        ctx = context(name)
        for path, digest in repo["files"].items():
            check_path(path)
            if not SHA.fullmatch(repo["sha"]) or not path.endswith(".md"):
                raise ValueError(name)
            target = folder / name / path
            if target.is_file():
                raw = target.read_bytes()
            else:
                url = f"https://raw.githubusercontent.com/{repo['repo']}/{ctx.commit_sha}/{path}"
                raw = httpx.get(url, timeout=30).raise_for_status().content
            if sha256(raw).hexdigest() != digest:
                raise ValueError(f"快照摘要不符 {name}/{path}")
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(raw)
            docs[ctx.repository_id, ctx.commit_sha, path] = raw.decode("utf8")
    return docs


def questions(docs):
    datasets, ids, seen = {}, set(), set()
    for split in ("dev", "holdout"):
        rows = []
        for line in (ROOT / f"{split}.jsonl").read_text(encoding="utf8").splitlines():
            row = json.loads(line)
            key = row["id"]
            query = " ".join(row["question"].casefold().split())
            if not query or query in seen or not key or key in ids:
                raise ValueError(f"重复题目或缺少内容 {key}")
            ids.add(key)
            seen.add(query)
            ctx = context(row["repository"])
            groups = row["evidence_groups"]
            if (not groups) != (row["category"] == "neg") or any(not group for group in groups):
                raise ValueError(f"无效证据组 {key}")
            for group in groups:
                for path, a, b in group:
                    lines = source_lines(docs[ctx.repository_id, ctx.commit_sha, path])
                    if not 1 <= a <= b <= len(lines) or not any(
                        s.strip() for s in lines[a - 1 : b]
                    ):
                        raise ValueError(f"证据行号错误 {key}")
            rows.append(row)
        datasets[split] = rows
    if {q["repository"] for q in datasets["dev"]} & {q["repository"] for q in datasets["holdout"]}:
        raise ValueError("开发集和验收集不能共用仓库")
    return datasets


@contextmanager
def fixed_documents(docs):
    """仅替换文件来源，避免拉取整个仓库。问题、标签和额外文件不会进入索引。"""

    def paths(repo, sha):
        return [p for rid, rev, p in docs if (rid, rev) == (repo.repository_id, sha)]

    def read(repo, sha, path):
        return docs[repo.repository_id, sha, path]

    with (
        patch.object(GitRepository, "source_paths", paths),
        patch.object(GitRepository, "read_text", read),
    ):
        yield


def prepare(docs):
    """仅在专用评测库执行，复用现有建索引逻辑和真实向量服务。"""
    from src.database.connection import create_tables, get_sync_db, sync_engine
    from src.database.models import DocumentIndex, Repository, RepositorySnapshot
    from src.rag.indexer import build_index, fail_index, prepare_index

    with sync_engine.begin() as conn:
        create_tables(conn)
    for name, repo in REPOS.items():
        ctx = context(name)
        with get_sync_db() as db:
            if not db.get(Repository, ctx.repository_id):
                db.add(
                    Repository(
                        id=ctx.repository_id,
                        url="https://github.com/" + repo["repo"],
                        status="READY",
                        job_id=uuid4(),
                    )
                )
            if not db.get(RepositorySnapshot, (ctx.repository_id, ctx.commit_sha)):
                db.add(RepositorySnapshot(**ctx.model_dump(), files=len(repo["files"])))
            db.flush()
            index, created = prepare_index(db, ctx.repository_id, ctx.commit_sha)
        if created:
            try:
                build_index(index.id)
            except Exception:
                fail_index(index.id, "BUILDING", "评测索引失败")
                raise
        expected = sum(
            len(chunk_markdown(rid, sha, path, text)[0])
            for (rid, sha, path), text in docs.items()
            if rid == ctx.repository_id
        )
        with get_sync_db() as db:
            index = db.get(DocumentIndex, index.id)
            if not index.is_active or index.status != "READY" or index.chunk_count != expected:
                raise ValueError(f"{name} 评测索引状态异常")
        print(name, expected, "chunks", flush=True)
