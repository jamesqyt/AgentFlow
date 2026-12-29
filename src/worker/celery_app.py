"""Celery 只负责领取、执行和保存任务，模型决策交给仓库工作流。"""

import asyncio
import os
from uuid import UUID

from celery import Celery
from sqlalchemy import update
from sqlalchemy.exc import OperationalError

from src.agents.workflow import run_workflow
from src.database.connection import get_sync_db
from src.database.models import Task, TaskStatus
from src.shared.logger import log_agent_action
from src.tools.schemas import ToolContext

celery_app = Celery(
    "agent_worker",
    broker=os.getenv("CELERY_BROKER_URL"),
    backend=os.getenv("CELERY_RESULT_BACKEND"),
)
celery_app.conf.update(
    imports=("src.worker.repository_tasks", "src.worker.document_tasks"),
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
)


@celery_app.task(bind=True, max_retries=2, default_retry_delay=3)
def execute_workflow(self, task_id: str) -> None:
    """消息只传任务 ID。重复投递不能让同一份调查再次调用模型。"""
    key = UUID(task_id)
    claim = (
        update(Task)
        .where(
            Task.id == key,
            Task.status == TaskStatus.PENDING.value,
            Task.investigation.is_not(None),
        )
        .values(status=TaskStatus.RUNNING.value)
        .returning(Task.prompt, Task.investigation)
    )
    try:
        with get_sync_db() as db:
            row = db.execute(claim).first()
    except OperationalError:
        # 仅在领取阶段重试。重试时仍要通过 PENDING 条件，不能重复执行已领取的任务。
        raise self.retry(exc=RuntimeError("领取调查任务时数据库暂不可用")) from None
    if row is None:
        return

    # 领取事务已经提交，等待 MCP 和模型响应时不占用数据库连接。
    finish = update(Task).where(Task.id == key, Task.status == TaskStatus.RUNNING.value)
    try:
        context = ToolContext.model_validate(row.investigation["snapshot"])
        log_agent_action(task_id, "Workflow", "开始仓库调查")
        # AI 工作流的执行入口
        result = asyncio.run(run_workflow(row.prompt, context))
        # 不把模型消息、查询内容或工具返回的整段源码存入日志和 Celery 后端。
        fields = (
            "stage",
            "tool",
            "call_id",
            "kind",
            "status",
            "attempts",
            "latency_ms",
            "error_code",
        )
        logs = [{k: step[k] for k in fields if k in step} for step in result["steps"]]
        # 需要用户补充材料也表示本次调查已结束，具体原因与执行状态分开保存。
        summary = ("sources", "open_questions", "required_inputs", "stop_reason", "usage")
        investigation = row.investigation | {field: result[field] for field in summary}
        # 协作摘要仅含可公开的结论、理由和用量，旧报告没有此字段。
        if "collaboration" in result:
            investigation["collaboration"] = result["collaboration"]
        with get_sync_db() as db:
            db.execute(
                finish.values(
                    status=TaskStatus.COMPLETED.value,
                    result=result["answer"],
                    investigation=investigation,
                    agent_logs=logs,
                )
            )
    except Exception as exc:
        # 工具层已经重试临时错误。整单重跑会重复计费，外部异常原文也可能包含密钥。
        # MCP 异步上下文可能把单个异常包装多层，记录具体类型以便定位。
        while isinstance(exc, ExceptionGroup) and len(exc.exceptions) == 1:
            exc = exc.exceptions[0]
        error = f"仓库调查失败（{type(exc).__name__}）"
        with get_sync_db() as db:
            db.execute(
                finish.values(
                    status=TaskStatus.FAILED.value,
                    investigation={**(row.investigation or {}), "error": error},
                )
            )
        log_agent_action(task_id, "Workflow", error, "failed")
        raise RuntimeError(error) from None
    log_agent_action(task_id, "Workflow", f"调查结束，记录 {len(logs)} 条工具反馈", "completed")
