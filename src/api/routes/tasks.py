"""提交仓库调查，按任务 ID 查询进度和结果。"""

import asyncio
from hashlib import sha256
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.schemas import (
    SupplementResponse,
    SupplementStatus,
    TaskCreate,
    TaskCreateResponse,
    TaskResponse,
    TaskSupplement,
)
from src.database.connection import get_db
from src.database.crud import (
    cancel_pending_supplement,
    create_task,
    get_task,
    report_options,
    reserve_supplement,
)
from src.database.models import Task, TaskRound, TaskStatus
from src.shared.redaction import redact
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
            .where(
                Task.id == task.id,
                Task.status == TaskStatus.PENDING,
                Task.report_version == 0,
                Task.active_request_id.is_(None),
            )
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


@router.post("/{task_id}/supplements", status_code=202, summary="在原仓库快照上补充材料并继续调查")
async def submit_supplement(task_id: UUID, request: TaskSupplement, db: Database) -> SupplementResponse:
    task = await get_task(db, task_id, lock=True)
    if task is None:
        raise HTTPException(404, "任务不存在")

    # 幂等判断优先于版本检查，已完成或失败的请求重放时也只返回原请求状态。
    key = request.request_id
    digest = sha256(request.content.encode()).hexdigest()
    attempt = await db.get(TaskRound, key)
    if attempt is None:
        version, remaining = report_options(task)
        if request.expected_version != version:
            raise HTTPException(409, "报告版本不匹配，请重新查询任务")
        if task.status != TaskStatus.COMPLETED or task.active_request_id or not remaining:
            raise HTTPException(409, "当前任务不可补充")
        content = redact(request.content)
        if not content.replace("[已脱敏]", "").strip():
            raise HTTPException(422, "脱敏后没有可用材料")
        attempt = TaskRound(
            id=key, task_id=task_id, base_version=version, supplement=content, content_hash=digest
        )
        if not await reserve_supplement(db, task, attempt):
            attempt = await db.get(TaskRound, key)
        else:
            try:
                # 队列中只放标识，材料由成功领取本轮任务的 Worker 读取。
                await asyncio.to_thread(
                    execute_workflow.apply_async, args=[str(task_id), str(key)], retry=False
                )
            except Exception:
                error = "补充调查入队失败"
                if await cancel_pending_supplement(db, attempt, error):
                    raise HTTPException(503, error) from None

    if attempt is None:
        raise HTTPException(409, "已有其他补充请求，请重新查询任务")
    if (
        attempt.task_id != task_id
        or attempt.base_version != request.expected_version
        or attempt.content_hash != digest
    ):
        raise HTTPException(409, "请求 ID 已用于其他任务、版本或内容")
    return SupplementResponse(
        task_id=task_id, request_id=key, base_version=attempt.base_version,
        target_version=attempt.base_version + 1, status=attempt.status, error=attempt.error,
    )


@router.get("/{task_id}", summary="查询调查进度、回答与来源，可按版本查看已发布报告")
async def get_task_status(
    task_id: UUID, db: Database, version: Annotated[int | None, Query(ge=1)] = None
) -> TaskResponse:
    # 同一条查询读取任务与最后一次请求的状态，避免并发发布时拼出不一致的结果。
    query = (
        select(
            Task, TaskRound.id.label("request_id"), TaskRound.base_version,
            TaskRound.status, TaskRound.error,
        )
        .outerjoin(TaskRound)
        .where(Task.id == task_id)
        .order_by(TaskRound.created_at.desc())
        .limit(1)
    )
    row = (await db.execute(query)).first()
    if row is None:
        raise HTTPException(404, "任务不存在")
    task = row.Task
    current, remaining = report_options(task)
    if version is not None and version != current:
        previous = None
        if version < current:
            previous = await db.scalar(
                select(TaskRound.previous_report).where(
                    TaskRound.task_id == task_id,
                    TaskRound.base_version == version,
                    TaskRound.status == TaskStatus.COMPLETED,
                )
            )
        if previous is None:
            raise HTTPException(404, "报告版本不存在")
        return TaskResponse(
            id=task.id, prompt=task.prompt, created_at=task.created_at,
            report_version=version, status=TaskStatus.COMPLETED, **previous,
        )

    response = TaskResponse.model_validate(task)
    response.report_version = current
    if version is not None:
        # 正在补充时，当前已发布版本依旧可读。
        response.status = TaskStatus.COMPLETED.value
        return response

    response.remaining_supplements = remaining
    response.can_supplement = (
        task.status == TaskStatus.COMPLETED and task.active_request_id is None and remaining > 0
    )
    if row.request_id:
        response.last_supplement = SupplementStatus.model_validate(row, from_attributes=True)
    return response
