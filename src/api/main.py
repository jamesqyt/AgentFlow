"""FastAPI application for the multi-agent system.	FastAPI 应用入口"""

import asyncio
import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager, suppress

import asyncpg
from fastapi import FastAPI, Request, WebSocket
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError

from src.api.routes.code import router as code_router
from src.api.routes.repositories import router as repositories_router
from src.api.routes.tasks import router as tasks_router
from src.api.routes.tasks import submit_supplement
from src.api.websocket import websocket_endpoint
from src.database import connection
from src.database.crud import HEARTBEAT_SECONDS, recover_stalled_tasks

logger = logging.getLogger(__name__)


async def _monitor_tasks() -> None:
    """巡检随 API 一起运行，即使 Worker 已退出、用户没有轮询也能回收任务。"""
    while True:
        try:
            async with connection.async_session_maker.begin() as db:
                await db.run_sync(recover_stalled_tasks)
        # 建立连接时，asyncpg 可能直接抛出数据库拒绝连接的异常。
        except (SQLAlchemyError, asyncpg.PostgresError, asyncpg.InterfaceError, OSError) as exc:
            logger.warning("任务巡检暂时失败（%s），下一轮重试", type(exc).__name__)
        await asyncio.sleep(HEARTBEAT_SECONDS)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    """建表完成后开始巡检，退出前先释放巡检占用的数据库连接。"""
    await connection.init_db()
    monitor = asyncio.create_task(_monitor_tasks())
    try:
        yield
    finally:
        monitor.cancel()
        with suppress(asyncio.CancelledError):
            await monitor
        await connection.close_db()


app = FastAPI(
    title="AgentFlow 代码仓库智能诊断助手",
    description="先导入仓库，再使用已登记的仓库 ID 和完整提交 SHA 提交问题，按任务 ID 查看回答和来源。",
    version="1.0.0",
    lifespan=lifespan,
)

# Include routers
app.include_router(tasks_router)
app.include_router(repositories_router)
app.include_router(code_router)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    # FastAPI 默认将校验失败的输入原样返回，现场日志可能包含未脱敏的凭证。
    if request.scope.get("endpoint") is submit_supplement:
        return JSONResponse(status_code=422, content={"detail": "请检查请求标识、版本号和补充材料格式"})
    return await request_validation_exception_handler(request, exc)


@app.get("/health")
async def health_check() -> dict[str, str]:
    """Health check endpoint for container orchestration."""
    return {"status": "healthy"}


@app.websocket("/ws/tasks/{task_id}")
async def ws_task_updates(websocket: WebSocket, task_id: str):
    """
    WebSocket endpoint for real-time task status updates.

    Connect to subscribe to updates for a specific task.
    """
    await websocket_endpoint(websocket, task_id)
