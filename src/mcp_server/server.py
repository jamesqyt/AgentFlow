"""通过官方 SDK 提供无状态、只读的仓库工具。"""

import os
import secrets
from pathlib import Path
from uuid import UUID

import uvicorn
from anyio import to_thread
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import CallToolResult, TextContent
from sqlalchemy import URL, text
from sqlalchemy.exc import SQLAlchemyError
from starlette.responses import PlainTextResponse

from src.repository.code_tools import CodeTools
from src.repository.git_provider import (
    GitRepository,
    RepositoryError,
    RestrictedPath,
    SourceNotFound,
    SourceTooLarge,
)
from src.tools.schemas import ToolContext, ToolExecutionResult

READER = "agentflow_mcp_reader"

mcp = FastMCP(      # 创建MCP Server实例
    "AgentFlow Repository",
    stateless_http=True,    # 无状态的http
    json_response=True,
    transport_security=TransportSecuritySettings(
        enable_dns_rebinding_protection=True,   # 启用 DNS Rebinding 防护
        allowed_hosts=["repository-mcp:8001", "127.0.0.1:8001", "localhost:8001"],  # 限制接受的 HTTP Host
        allowed_origins=["http://localhost:8001", "http://127.0.0.1:8001"],
    ),
)


def configure_reader():
    """数据库模块在导入时创建连接池，必须先为独立 MCP 进程设置只读连接。"""
    password = Path("/run/agentflow/password").read_text().strip()
    url = URL.create(
        "postgresql", username=READER, password=password, host="db", database="agent_db",
        query={"connect_timeout": "4"},
    )
    os.environ["DATABASE_URL"] = url.render_as_string(hide_password=False)

    from src.database.connection import sync_engine

    if sync_engine.url != url:
        raise RuntimeError("MCP 数据库连接已提前初始化，请检查导入顺序")
    with sync_engine.connect() as db:
        if db.scalar(text("SELECT current_user")) != READER:
            raise RuntimeError("MCP 未使用专用只读账号")


def get_repository_url(context: ToolContext) -> str:
    """源码和文档工具共用快照校验，访问未登记版本时不发起检索。"""
    from src.database.connection import sync_engine

    if sync_engine.url.username != READER:
        raise RestrictedPath("MCP 只读连接未初始化")
    with sync_engine.connect() as db:
        url = db.scalar(
            text("SELECT r.url FROM repositories r JOIN repository_snapshots s "
                 "ON r.id = s.repository_id WHERE r.id = :repository_id "
                 "AND s.commit_sha = :commit_sha"),
            context.model_dump(),
        )
    if not url:
        raise SourceNotFound("该仓库尚未登记此版本")
    return url


def execute(name: str, repository_id: UUID, commit_sha: str, **arguments) -> ToolExecutionResult:
    """工具名称由下面的注册函数指定，不接受客户端传来的任意方法名。"""
    failure = ToolExecutionResult.failure
    try:
        context = ToolContext(repository_id=repository_id, commit_sha=commit_sha)
        url = get_repository_url(context)
        if name == "search_docs":
            # 延迟导入，确保检索器与源码工具使用同一个只读连接池。
            from src.rag.retriever import DocumentRetriever

            # 检索器已封装状态和引用，直接保留 partial、empty 及错误码。
            return DocumentRetriever(context).search(arguments["query"])

        tools = CodeTools(GitRepository(repository_id), url, commit_sha)
        data = getattr(tools, name)(**arguments)
        return ToolExecutionResult.from_data(name, data)

    except RestrictedPath:
        return failure(name, "ACCESS_DENIED", "该路径禁止访问")
    except SourceNotFound as exc:
        return failure(name, "NOT_FOUND", str(exc))
    except SourceTooLarge as exc:
        return failure(name, "TOO_LARGE", str(exc))
    except ValueError:
        return failure(name, "INVALID_ARGUMENT", "请核对版本、行号或检索参数")
    except (RepositoryError, SQLAlchemyError, OSError):
        return failure(name, "UNAVAILABLE", "仓库读取服务暂不可用", True)


async def invoke(name: str, repository_id: UUID, commit_sha: str, **args) -> CallToolResult:
    """ 异步执行和 MCP 结果封装 """
    # execute()中包含了多个可能阻塞线程(事件循环)的同步操作，所以放到to_thread.run_sync里面；需要等待这个执行完才能继续执行
    result = await to_thread.run_sync(lambda: execute(name, repository_id, commit_sha, **args)) # 在这里**arg是展开字典并传递命名参数
    # await 会让当前协程等待结果，同时允许事件循环调度其他协程。
    return CallToolResult(
        isError=result.status == "error",
        structuredContent=result.model_dump(),  # Python 字典
        content=[TextContent(type="text", text=result.model_dump_json())],  # JSON 字符串
    )


@mcp.tool()
async def list_files(repository_id: UUID, commit_sha: str, directory: str = "",
                     depth: int = 2, limit: int = 100, offset: int = 0) -> CallToolResult:
    """列出仓库目录中的文件。空字符串为根目录，depth=1 只查看当前层。"""
    return await invoke("list_files", repository_id, commit_sha, directory=directory,
                        depth=depth, limit=limit, offset=offset)

@mcp.tool()
async def read_file(repository_id: UUID, commit_sha: str, path: str, start_line: int = 1,
                    end_line: int | None = None) -> CallToolResult:
    """读取相对路径的源码原文。行号从 1 开始，包含结束行；截断后用 next_line 续读。"""
    return await invoke("read_file", repository_id, commit_sha, path=path,
                        start_line=start_line, end_line=end_line)

@mcp.tool()
async def search_docs(repository_id: UUID, commit_sha: str, query: str) -> CallToolResult:
    """检索当前版本的项目文档，适合查询使用方式、配置和架构说明。实际代码行为请用源码工具核实。"""
    return await invoke("search_docs", repository_id, commit_sha, query=query)


@mcp.tool()
async def search_code(repository_id: UUID, commit_sha: str, query: str,
                      file_pattern: str = "*", limit: int = 20) -> CallToolResult:
    """按区分大小写的单行关键词搜索源码，支持 *.py 等文件过滤条件。"""
    return await invoke("search_code", repository_id, commit_sha, query=query,
                        file_pattern=file_pattern, limit=limit)


@mcp.tool()
async def find_definition(repository_id: UUID, commit_sha: str, symbol: str,
                          file_pattern: str = "*.py", limit: int = 20) -> CallToolResult:
    """按单个 Python 标识符定位函数、方法或类的定义。"""
    return await invoke("find_definition", repository_id, commit_sha, symbol=symbol,
                        file_pattern=file_pattern, limit=limit)


@mcp.tool()
async def find_references(repository_id: UUID, commit_sha: str, symbol: str,
                          file_pattern: str = "*.py", limit: int = 20) -> CallToolResult:
    """查找 Python 符号的候选导入、调用和引用，不能直接证明运行时调用关系。"""
    return await invoke("find_references", repository_id, commit_sha, symbol=symbol,
                        file_pattern=file_pattern, limit=limit)


def create_app():
    """创建服务应用并增加身份认证"""
    app = mcp.streamable_http_app()
    expected = b"Bearer " + Path("/run/agentflow/token").read_bytes().strip()
    if len(expected) < 39:
        raise RuntimeError("MCP 服务凭证未初始化")
    configure_reader()

    async def authenticated(scope, receive, send):
        """ 参数是：连接的请求信息、接受的请求数据、返回客户端的响应"""
        if scope["type"] == "http":
            supplied = dict(scope["headers"]).get(b"authorization", b"")
            if not secrets.compare_digest(supplied, expected):
                return await PlainTextResponse("Unauthorized", 401)(scope, receive, send)
        await app(scope, receive, send)

    return authenticated


if __name__ == "__main__":
    #	启动网络服务
    uvicorn.run(create_app(), host="0.0.0.0", port=8001)
