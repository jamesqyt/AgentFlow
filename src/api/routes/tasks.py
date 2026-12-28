"""提交仓库调查，按任务 ID 查询进度和结果。"""

import asyncio
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.schemas import TaskCreate, TaskCreateResponse, TaskResponse
from src.database.connection import get_db
from src.database.crud import create_task, get_task
from src.database.models import Task, TaskStatus
from src.worker.celery_app import execute_workflow

router = APIRouter(prefix="/api/v1/tasks", tags=["tasks"])
Database = Annotated[AsyncSession, Depends(get_db)]


@router.post("", status_code=202, summary="提交指定仓库版本的调查任务")
async def start_task(request: TaskCreate, db: Database) -> TaskCreateResponse:
    task = await create_task(db, request.prompt, request.snapshot)
    if task is None:
        raise HTTPException(404, "该仓库尚未登记此版本")

    try:
        # Celery 的消息投递是同步操作，不在 API 的事件循环中等待队列连接。
        await asyncio.to_thread(execute_workflow.apply_async, args=[str(task.id)], retry=False)
    except Exception:
        # 投递超时时 Worker 可能已收到消息，仅更新尚未被领取的任务。
        error = "调查任务入队失败"
        failed = await db.scalar(
            update(Task)
            .where(Task.id == task.id, Task.status == TaskStatus.PENDING.value)
            .values(
                status=TaskStatus.FAILED.value,
                investigation={**task.investigation, "error": error},
            )
            .returning(Task.id)
        )
        await db.commit()
        if failed is not None:
            raise HTTPException(503, error) from None
        # Worker 已经领取，消息确实送达。返回原任务 ID，避免用户重新提交。
        await db.refresh(task)

    return TaskCreateResponse(task_id=task.id, status=task.status)


@router.get("/{task_id}", summary="查询调查进度、回答与来源")
async def get_task_status(task_id: UUID, db: Database) -> TaskResponse:
    task = await get_task(db, task_id)
    if task is None:
        raise HTTPException(404, "任务不存在")
    return TaskResponse.model_validate(task)
