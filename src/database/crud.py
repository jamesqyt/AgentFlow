"""调查任务的创建与查询。"""

from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from src.tools.schemas import ToolContext

from .models import RepositorySnapshot, Task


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


async def get_task(db: AsyncSession, task_id: UUID) -> Task | None:
    return await db.get(Task, task_id)
