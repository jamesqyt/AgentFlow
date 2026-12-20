"""源码工具的 HTTP 入口。工具本身不依赖 FastAPI，后续可由 MCP 复用。"""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Path

from src.api.routes.repositories import lookup
from src.database.connection import get_sync_db
from src.database.models import RepositorySnapshot
from src.repository.code_tools import CodeTools
from src.repository.git_provider import (
    GitRepository,
    RepositoryError,
    RestrictedPath,
    SourceNotFound,
    SourceTooLarge,
)

router = APIRouter(
    prefix="/api/v1/repositories/{repository_id}/revisions/{commit_sha}",
    tags=["code"],
)


def get_code_tools(repository_id: UUID, commit_sha: Annotated[str, Path(pattern="^[0-9a-f]{40}$")]):
    """先核对仓库与版本，再释放数据库连接，最后执行 Git 查询。"""
    with get_sync_db() as db:
        repo = lookup(db, repository_id)
        if not db.get(RepositorySnapshot, (repository_id, commit_sha)):
            raise HTTPException(404, "该仓库尚未登记此版本")
        tools = CodeTools(GitRepository(repository_id), repo.url, commit_sha)

    # yield 后的异常来自本次请求执行的工具，统一转换为 HTTP 状态码。
    try:
        yield tools
    except RestrictedPath as exc:
        raise HTTPException(403, str(exc)) from exc
    except SourceNotFound as exc:
        raise HTTPException(404, str(exc)) from exc
    except SourceTooLarge as exc:
        raise HTTPException(413, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except RepositoryError as exc:
        raise HTTPException(503, str(exc)) from exc


Tools = Annotated[CodeTools, Depends(get_code_tools)]


@router.get("/files", summary="列出指定目录中的文件")
def list_files(tools: Tools, directory: str = "", depth: int = 2, limit: int = 100,
               offset: int = 0) -> dict:
    return tools.list_files(directory, depth, limit, offset)


@router.get("/search", summary="按关键词搜索源码")
def search_code(tools: Tools, query: str, file_pattern: str = "*", limit: int = 20) -> dict:
    return tools.search_code(query, file_pattern, limit)


@router.get("/file", summary="按行号读取文件原文")
def read_file(tools: Tools, path: str, start_line: int = 1, end_line: int | None = None) -> dict:
    return tools.read_file(path, start_line, end_line)


@router.get("/definitions", summary="查找 Python 定义")
def find_definition(tools: Tools, symbol: str, file_pattern: str = "*.py", limit: int = 20) -> dict:
    return tools.find_definition(symbol, file_pattern, limit)


@router.get("/references", summary="查找 Python 候选引用")
def find_references(tools: Tools, symbol: str, file_pattern: str = "*.py", limit: int = 20) -> dict:
    return tools.find_references(symbol, file_pattern, limit)
