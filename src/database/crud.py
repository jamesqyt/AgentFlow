"""调查任务的创建与查询。"""

from datetime import UTC, datetime, timedelta
from uuid import UUID

from sqlalchemy import func, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from src.tools.schemas import ToolContext

from .models import MAX_REPORT_VERSION, RepositorySnapshot, Task, TaskRound, TaskStatus

HEARTBEAT_SECONDS = 30
HEARTBEAT_TIMEOUT = timedelta(minutes=5)


async def create_task(db: AsyncSession, prompt: str, snapshot: ToolContext) -> Task | None:
    """只接受已登记的仓库快照，后续同步仓库不会改变本次调查的版本。"""
    key = (snapshot.repository_id, snapshot.commit_sha)
    if await db.get(RepositorySnapshot, key) is None:
        return None

    task = Task(prompt=prompt, investigation={"snapshot": snapshot.model_dump(mode="json")})
    db.add(task)
    # Worker 使用独立数据库连接，必须在投递消息前提交事务。
    await db.commit()
    return task


async def get_task(db: AsyncSession, task_id: UUID, *, lock: bool = False) -> Task | None:
    return await db.get(Task, task_id, with_for_update=True if lock else None)


def report_options(task: Task) -> tuple[int, int]:
    """返回已发布版本和剩余补充次数。兼容升级前的有效报告，查询时不改写旧库。"""
    info = task.investigation or {}
    if not (task.result or "").strip() or info.get("stop_reason") not in (
        "ANSWER_READY", "INSUFFICIENT_EVIDENCE", "NEEDS_USER_INPUT"
    ):
        return task.report_version, 0
    try:
        ToolContext.model_validate(info.get("snapshot"))
    except ValueError:
        return task.report_version, 0
    if not task.report_version and task.status != TaskStatus.COMPLETED:
        return 0, 0
    version = task.report_version or 1
    return version, max(0, MAX_REPORT_VERSION - version)


async def reserve_supplement(db: AsyncSession, task: Task, attempt: TaskRound) -> bool:
    """同一事务内占用任务、登记请求。失败时调用方再检查是否为并发重放。"""
    claimed = await db.scalar(
        update(Task)
        .where(
            Task.id == task.id,
            Task.status == TaskStatus.COMPLETED,
            Task.report_version == task.report_version,
            Task.active_request_id.is_(None),
        )
        .values(
            status=TaskStatus.PENDING.value,
            active_request_id=attempt.id,
            report_version=attempt.base_version,
            updated_at=Task.updated_at,  # 发布新版之前保留上一版的时间。
        )
        .returning(Task.id)
    )
    if claimed is None:
        await db.rollback()
        return False
    db.add(attempt)
    try:
        await db.commit()
        return True
    except IntegrityError:
        # 不同任务可能同时使用同一个请求 ID，由主键保证全局唯一。
        await db.rollback()
        if await db.get(TaskRound, attempt.id) is None:
            raise
        return False


async def cancel_pending_supplement(db: AsyncSession, attempt: TaskRound, error: str) -> bool:
    """仅撤回本次尚未领取的请求。投递超时后 Worker 可能已开始执行。"""
    restored = await db.scalar(
        update(Task)
        .where(
            Task.id == attempt.task_id,
            Task.status == TaskStatus.PENDING,
            Task.active_request_id == attempt.id,
            Task.report_version == attempt.base_version,
        )
        .values(status=TaskStatus.COMPLETED.value, active_request_id=None, updated_at=Task.updated_at)
        .returning(Task.id)
    )
    if restored is None:
        await db.refresh(attempt)
        return False
    attempt.status = TaskStatus.FAILED.value
    attempt.error = error
    attempt.supplement = None
    attempt.finished_at = datetime.now(UTC)
    await db.commit()
    return True


def fail_running_task(db: Session, task: Task, error: str) -> None:
    """调用方已锁定本轮任务。主动报错和 Worker 失联使用同一套回退逻辑。"""
    if task.active_request_id is None:
        task.status = TaskStatus.FAILED.value
        task.investigation = {**(task.investigation or {}), "error": error}
    else:
        # 先写对应请求，再一次性更新任务，避免查询触发提前刷盘而改变旧报告时间。
        db.execute(
            update(TaskRound)
            .where(
                TaskRound.id == task.active_request_id,
                TaskRound.task_id == task.id,
                TaskRound.base_version == task.report_version,
                TaskRound.status == TaskStatus.RUNNING,
            )
            .values(
                status=TaskStatus.FAILED.value, error=error,
                supplement=None, finished_at=datetime.now(UTC),
            )
        )
        task.status = TaskStatus.COMPLETED.value
        task.active_request_id = None
        task.updated_at = Task.updated_at  # 恢复上一份报告，保留它的发布时间。
    task.run_started_at = task.heartbeat_at = None


def recover_stalled_tasks(db: Session) -> None:
    """只回收失去心跳的调查，不给排队时间或模型执行时长设上限。"""
    cutoff = db.scalar(select(func.now())) - HEARTBEAT_TIMEOUT
    # 与心跳、发布共用任务行锁。多个 API 实例同时巡检时，跳过正在处理的行。
    query = (
        select(Task)
        .where(
            Task.status == TaskStatus.RUNNING,
            Task.investigation.is_not(None),
            or_(Task.heartbeat_at.is_(None), Task.heartbeat_at < cutoff),
        )
        .with_for_update(skip_locked=True)
    )
    for task in db.scalars(query):
        if task.heartbeat_at is None:
            # 升级前已经在执行的任务没有心跳，先给它一个完整的等待窗口。
            task.heartbeat_at = func.now()
            task.updated_at = Task.updated_at
            continue
        fail_running_task(db, task, "Worker 心跳超时，本轮调查已停止，请重新提交")
