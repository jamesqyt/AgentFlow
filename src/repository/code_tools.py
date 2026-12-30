"""绑定到一个仓库快照的五个只读工具，供 API 和 MCP 服务共用。"""

import ast
from fnmatch import fnmatchcase
from urllib.parse import quote

from src.repository import python_symbols
from src.repository.git_provider import (
    SHA,
    GitRepository,
    RepositoryError,
    SourceTooLarge,
    canonical_url,
    check_path,
)

MAX_LINES = 200
MAX_CHARS = 16000
MAX_SEARCH_FILES = 60
PREVIEW_CHARS = 300


def source_lines(text: str) -> list[str]:
    """按 Git 的换行符计数。末尾的换行不额外占一行。"""
    if not text:
        return []
    return [line.removesuffix("\r") for line in text.removesuffix("\n").split("\n")]


def blob_base_url(url: str, commit_sha: str) -> str:
    """源码和文档引用都固定到完整提交，避免分支更新后链接指向另一版原文。"""
    if not SHA.fullmatch(commit_sha):
        raise ValueError("需要完整的 40 位提交 SHA")
    return f"{canonical_url(url)}/blob/{commit_sha}/"


def source_location(base_url: str, path: str, start: int, end: int) -> dict:
    anchor = f"#L{start}" if start == end else f"#L{start}-L{end}"
    return {
        "path": path, "start_line": start, "end_line": end,
        "url": base_url + quote(path) + anchor,
    }


class CodeTools:
    def __init__(self, repo: GitRepository, url: str, commit_sha: str):
        self.repo = repo
        self.sha = commit_sha
        self.base_url = blob_base_url(url, commit_sha)

    def _result(self, **data) -> dict:
        """每次返回版本信息，确保不同版本的证据不会混淆。"""
        return {"repository_id": str(self.repo.repository_id), "commit_sha": self.sha, **data}

    def list_files(self, directory: str = "", depth: int = 2, limit: int = 100,
                   offset: int = 0) -> dict:
        """从指定目录向下列出文件。depth=1 仅列当前层，空目录名表示仓库根目录。"""
        if not 1 <= depth <= 100 or not 1 <= limit <= 500 or offset < 0:
            raise ValueError("目录深度、分页数量或起点无效")
        prefix = ""
        if directory:
            check_path(directory.removesuffix("/"))
            prefix = directory.removesuffix("/") + "/"
        files = []
        for path in self.repo.source_paths(self.sha):
            if path.startswith(prefix) and path[len(prefix):].count("/") < depth:
                files.append(path)
        end = offset + limit
        return self._result(files=files[offset:end], total=len(files), truncated=end < len(files),
                            next_offset=end if end < len(files) else None)

    def read_file(self, path: str, start_line: int = 1, end_line: int | None = None) -> dict:
        """读取闭区间 [start_line, end_line]，行号从 1 开始。"""
        if start_line < 1 or (end_line is not None and end_line < start_line):
            raise ValueError("起始行必须为正数，结束行不能小于起始行")
        lines = source_lines(self.repo.read_text(self.sha, path))
        if start_line > max(1, len(lines)):
            raise ValueError("起始行超出文件范围")
        if not lines:
            return self._result(path=path, url=self.base_url + quote(path), content="",
                                start_line=None, end_line=None, total_lines=0,
                                truncated=False, next_line=None)

        requested_end = min(end_line or len(lines), len(lines))
        stop = min(requested_end, start_line + MAX_LINES - 1)
        # 只在完整行之间截断，避免把半行代码作为完整证据。
        selected = []
        remaining = MAX_CHARS
        for line in lines[start_line - 1:stop]:
            if len(line) > remaining:
                break
            selected.append(line)
            remaining -= len(line) + 1
        if not selected:
            raise SourceTooLarge("单行内容超过读取上限")
        last = start_line + len(selected) - 1
        return self._result(**source_location(self.base_url, path, start_line, last),
                            content="\n".join(selected),
                            total_lines=len(lines), truncated=last < requested_end,
                            next_line=last + 1 if last < len(lines) else None)

    def search_code(self, query: str, file_pattern: str = "*", limit: int = 20) -> dict:
        """区分大小写的字面量搜索，支持 *.py 和 src/agents/* 等文件过滤条件。"""
        return self._search(query, file_pattern, limit, "text")

    def find_definition(self, symbol: str, file_pattern: str = "*.py", limit: int = 20) -> dict:
        """查找 Python 函数、异步函数、方法和类的定义。"""
        return self._search(symbol, file_pattern, limit, "definition")

    def find_references(self, symbol: str, file_pattern: str = "*.py", limit: int = 20) -> dict:
        """查找 Python 候选引用，不会把注释中的名称当成调用。"""
        return self._search(symbol, file_pattern, limit, "reference")

    def _search(self, query: str, pattern: str, limit: int, mode: str) -> dict:
        if not query.strip() or len(query) > 200 or any(c in query for c in "\r\n\0"):
            raise ValueError("请输入 1 到 200 个字符的单行关键词")
        if mode != "text" and not query.isidentifier():
            raise ValueError("请输入单个 Python 标识符")
        if not 1 <= limit <= 100 or not 1 <= len(pattern) <= 200:
            raise ValueError("结果数量或文件过滤条件无效")

        matches, skipped = [], []
        paths = [path for path in self.repo.source_paths(self.sha, query)
                 if fnmatchcase(path, pattern) and (mode == "text" or path.endswith(".py"))]
        # 先用 Git 缩小范围，再逐个读取候选文件。单次调查限制解析的文件数量。
        truncated = len(paths) > MAX_SEARCH_FILES
        for path in paths[:MAX_SEARCH_FILES]:
            try:
                text = self.repo.read_text(self.sha, path)
            except RepositoryError as exc:
                skipped.append({"path": path, "reason": str(exc)})
                continue
            lines = source_lines(text)
            if mode == "text":
                hits = [(i, "text", i) for i, line in enumerate(lines, 1) if query in line]
            else:
                try:
                    tree = ast.parse(text)
                except (SyntaxError, ValueError, RecursionError):
                    skipped.append({"path": path, "reason": "无法解析 Python 语法，请改用文本搜索"})
                    continue
                finder = python_symbols.definitions if mode == "definition" else python_symbols.references
                hits = sorted(set(finder(tree, query)))

            for line, kind, end in hits:
                if len(matches) == limit:
                    truncated = True
                    break
                content = lines[line - 1]
                matches.append({
                    **source_location(self.base_url, path, line, end), "kind": kind,
                    "preview": content[:PREVIEW_CHARS],
                    "preview_truncated": len(content) > PREVIEW_CHARS,
                })
            if len(matches) == limit and (truncated or path != paths[-1]):
                truncated = True
                break

        # skipped 非空时，空结果只能表示在成功读取的部分中未找到。
        return self._result(matches=matches, truncated=truncated, skipped=skipped)
