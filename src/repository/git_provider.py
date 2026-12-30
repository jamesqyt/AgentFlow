"""Read Git objects without ever checking out or executing repository content."""

import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

ROOT = Path(os.getenv("REPOSITORY_ROOT", "/data/repositories"))
MAX_BYTES = 256 * 1024 * 1024
MAX_FILES = 25000
MAX_FILE_BYTES = 512 * 1024
SHA = re.compile(r"[0-9a-f]{40}")
GITHUB = re.compile(r"https://github\.com/([a-z0-9][a-z0-9-]{0,38})/([a-z0-9._-]{1,104})/?", re.I | re.ASCII)


class RepositoryError(Exception):
    """Public failure reason. Do not expose Git stderr or local paths."""


# 保留仓库模块对外提供的异常名，调用方可按类型区分读取失败的原因。
class RestrictedPath(RepositoryError):  # noqa: N818
    """禁止读取的路径，例如仓库外部路径或密钥文件。"""


class SourceNotFound(RepositoryError):  # noqa: N818
    """在指定版本中没有找到该文件。"""


class SourceTooLarge(RepositoryError):  # noqa: N818
    """文件超过单次读取上限。"""


def check_path(path: str) -> None:
    """列目录、搜索和读取共用同一套规则，避免通过搜索绕过读取限制。"""
    parts = path.lower().split("/")
    if (not path or "\\" in path or any(ord(c) < 32 for c in path)
            or any(part in ("", ".", "..", ".git", ".ssh") or part.startswith(".env")
                   for part in parts)
            or parts[-1] in {"id_rsa", "id_ed25519", "credentials.json"}
            or parts[-1].endswith((".key", ".pem", ".p12", ".pfx"))):
        raise RestrictedPath("Invalid or restricted source location")


def canonical_url(value: str) -> str:
    match = GITHUB.fullmatch(value.strip())
    if not match:
        raise ValueError("Expected https://github.com/owner/repository")
    owner, name = match.groups()
    name = name.lower().removesuffix(".git")
    if not name.strip(".") or len(name) > 100 or owner.endswith("-"):
        raise ValueError("Invalid GitHub repository")
    return f"https://github.com/{owner.lower()}/{name}"


def validate_revision(value: str | None) -> str | None:
    if value is None:
        return None
    if (not 1 <= len(value) <= 255 or value.startswith(("-", "/"))
            or re.search(r"[\s\x00-\x1f\x7f~^:?*\[\\]|\.\.|@\{", value)
            or any(not part or part.startswith(".") or part.endswith((".", ".lock"))
                   for part in value.split("/"))):
        raise ValueError("Invalid branch, tag or commit")
    return value


@dataclass(frozen=True)
class Snapshot:
    sha: str
    branches: list[str]
    tags: list[str]
    files: int


class GitRepository:
    def __init__(self, repository_id: UUID, root: Path = ROOT):
        self.repository_id = repository_id
        self.path = root / f"{repository_id.hex}.git"

    def git(self, *args: str, timeout: int = 20) -> bytes:
        env = {k: os.environ[k] for k in ("PATH", "SYSTEMROOT", "TEMP", "TMP") if k in os.environ}
        env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
                   GIT_TERMINAL_PROMPT="0", GIT_ALLOW_PROTOCOL="https",
                   GIT_NO_REPLACE_OBJECTS="1", LC_ALL="C")
        try:
            return subprocess.run(
                ["git", "-c", "http.followRedirects=false", "-c", "gc.auto=0",
                 "-c", "core.hooksPath=" + os.devnull, *args],
                cwd=self.path, env=env, check=True, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, timeout=timeout,
            ).stdout
        except subprocess.TimeoutExpired:
            raise RepositoryError("Git operation timed out") from None
        except subprocess.CalledProcessError as exc:
            # git grep 返回 1 表示正常执行但没有匹配项，不能当成 Git 故障。
            if args[0] == "grep" and exc.returncode == 1:
                return b""
            raise RepositoryError("Git operation failed; check public access and revision") from None
        except OSError:
            raise RepositoryError("Git operation failed; check public access and revision") from None

    def sync(self, url: str, revision: str | None) -> Snapshot:
        url = canonical_url(url)
        validate_revision(revision)
        self.path.mkdir(parents=True, exist_ok=True)
        if not (self.path / "HEAD").exists():
            self.git("init", "--bare", "--quiet", ".")
        self.git("fetch", "--atomic", "--prune", "--no-tags", "--no-recurse-submodules",
                 url + ".git", "+HEAD:refs/import/default",
                 "+refs/heads/*:refs/import/branches/*", "+refs/tags/*:refs/import/tags/*",
                 timeout=120)
        return self.snapshot(revision)

    def snapshot(self, revision: str | None) -> Snapshot:
        validate_revision(revision)
        if sum(p.stat().st_size for p in self.path.rglob("*") if p.is_file()) > MAX_BYTES:
            raise RepositoryError("Repository cache exceeds 256 MiB")
        refs = self.git("for-each-ref", "--format=%(refname)", "refs/import/").decode().splitlines()
        branches = [r.removeprefix("refs/import/branches/") for r in refs if r.startswith("refs/import/branches/")]
        tags = [r.removeprefix("refs/import/tags/") for r in refs if r.startswith("refs/import/tags/")]
        if revision is None:
            ref = "refs/import/default"
        elif revision in branches:
            ref = "refs/import/branches/" + revision
        elif revision in tags:
            ref = "refs/import/tags/" + revision
        elif re.fullmatch(r"[0-9a-fA-F]{7,40}", revision):
            ref = revision.lower()
        else:
            raise RepositoryError("Unknown branch or tag")
        sha = self.git("rev-parse", "--verify", "--end-of-options", ref + "^{commit}").decode().strip()
        if not SHA.fullmatch(sha):
            raise RepositoryError("Invalid commit")
        files = self.git("ls-tree", "-r", "-z", "--name-only", sha).count(b"\0")
        if files > MAX_FILES:
            raise RepositoryError("Snapshot exceeds 25000 entries")
        self.git("update-ref", "refs/snapshots/" + sha, sha)
        return Snapshot(sha, branches, tags, files)

    def source_paths(self, sha: str, query: str | None = None) -> list[str]:
        """只返回已固定版本中的普通文件。搜索时让 Git 先筛选文件名。"""
        if not SHA.fullmatch(sha):
            raise RepositoryError("Invalid commit")
        ref = "refs/snapshots/" + sha
        candidates = None
        if query is not None:
            # -F 按字面量匹配；-l 只取文件名，避免把大量源码直接读进内存。
            raw = self.git("grep", "--no-textconv", "-I", "-F", "-l", "-z", "-e", query, ref, "--")
            candidates = {item.partition(b":")[2] for item in raw.split(b"\0") if item}

        paths = []
        for entry in self.git("ls-tree", "-r", "-z", ref).split(b"\0"):
            if not entry.startswith((b"100644 blob ", b"100755 blob ")):
                continue  # 跳过符号链接、子模块和目录
            name = entry.partition(b"\t")[2]
            if candidates is not None and name not in candidates:
                continue
            try:
                path = name.decode("utf-8")
                check_path(path)
            except (UnicodeDecodeError, RestrictedPath):
                continue
            paths.append(path)
        return paths

    def read_text(self, sha: str, path: str) -> str:
        check_path(path)
        if not SHA.fullmatch(sha):
            raise RepositoryError("Invalid commit")
        entry = self.git("--literal-pathspecs", "ls-tree", "-z", "refs/snapshots/" + sha, "--", path)
        if not entry:
            raise SourceNotFound("File not found in snapshot")
        if not entry.startswith((b"100644 blob ", b"100755 blob ")):
            raise RestrictedPath("Not a regular file")
        oid = entry.split(b"\t", 1)[0].split()[2].decode()
        if int(self.git("cat-file", "-s", oid)) > MAX_FILE_BYTES:
            raise SourceTooLarge("File exceeds 512 KiB")
        raw = self.git("cat-file", "blob", oid)
        if b"\0" in raw:
            raise RepositoryError("Binary file")
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            raise RepositoryError("Expected UTF-8 text") from None
