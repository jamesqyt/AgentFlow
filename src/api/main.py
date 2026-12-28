"""FastAPI application for the multi-agent system.	FastAPI 应用入口"""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket

from src.api.routes.code import router as code_router
from src.api.routes.repositories import router as repositories_router
from src.api.routes.tasks import router as tasks_router
from src.api.websocket import websocket_endpoint
from src.database.connection import close_db, init_db


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    """
    Application lifespan manager.

    - Initializes database tables on startup
    - Closes database connections on shutdown
    """
    # Startup
    await init_db()
    yield
    # Shutdown
    await close_db()


app = FastAPI(
    title="AgentFlow 仓库调查",
    description="先导入仓库，再使用已登记的仓库 ID 和完整提交 SHA 提交问题，按任务 ID 查看回答和来源。",
    version="0.1.0",
    lifespan=lifespan,
)

# Include routers
app.include_router(tasks_router)
app.include_router(repositories_router)
app.include_router(code_router)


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
