"""Celery 只负责领取、执行和保存任务，模型决策交给仓库工作流。"""

import asyncio
import os
from datetime import UTC, datetime
from threading import Event, Thread
from uuid import UUID

from celery import Celery
from celery.utils.time import get_exponential_backoff_interval
from sqlalchemy import func, select, update
from sqlalchemy.exc import InterfaceError, OperationalError, SQLAlchemyError
from sqlalchemy.exc import TimeoutError as PoolTimeout

from src.agents.research_agent import HARD_STOPS
from src.agents.workflow import run_workflow
from src.database.connection import get_sync_db
from src.database.crud import HEARTBEAT_SECONDS, fail_running_task
from src.database.models import Task, TaskRound, TaskStatus
from src.shared.logger import log_agent_action
from src.shared.redaction import redact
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


def _continuation(row, attempt: TaskRound, history: list[dict]) -> dict:
    """从已发布的各版报告提取线索，只传上一版回答，不重放对话和原始日志。"""
    observations, locations = [], {}
    reports = [item["investigation"] for item in history] + [row.investigation]
    for version, report in enumerate(reports, 1):
        if version > 1:
            observations.append(report["diagnosis_update"]["observation_summary"])
        for source in report.get("sources", []):
            # 同一位置多次核对时标注最近一次的版本，不把旧工具调用算作本轮证据。
            path, start, end = source["path"], source["start_line"], source["end_line"]
            locations[path, start, end] = {
                "version": version, "path": path, "start_line": start, "end_line": end,
            }
    return {
        "base_version": attempt.base_version,
        "previous_answer": row.result,
        "previous_sources": list(locations.values()),
        "open_questions": row.investigation.get("open_questions", []),
        "required_inputs": row.investigation.get("required_inputs", []),
        "previous_observations": observations,
        "new_observation": attempt.supplement,
    }


def _public_text(value, material: str):
    """只处理模型生成的公开文字，防止回答、复核理由等字段原样复述整段材料。"""
    if isinstance(value, str):
        if len(material) >= 20:
            value = value.replace(material, "[已省略原始材料]")
        return redact(value)
    if isinstance(value, list):
        return [_public_text(item, material) for item in value]
    if isinstance(value, dict):
        return {k: _public_text(v, material) for k, v in value.items()}
    return value


def _heartbeat(task_id: str, running: tuple, stopped: Event) -> None:
    """独立更新心跳，等待模型返回时也能表明 Worker 仍在工作。"""
    beat = update(Task).where(*running).values(heartbeat_at=func.now(), updated_at=Task.updated_at)
    while not stopped.wait(HEARTBEAT_SECONDS):
        try:
            # 每次只借用一个短连接，不能在线程间共享领取任务时的 Session。
            with get_sync_db() as db:
                if not db.execute(beat).rowcount:
                    return
        except (SQLAlchemyError, OSError):
            log_agent_action(task_id, "Workflow", "心跳写入失败，等待下一轮重试")


@celery_app.task(bind=True, max_retries=None)
def execute_workflow(self, task_id: str, request_id: str | None = None) -> None:
    """消息只传标识。首次调查、续查和重投都必须命中本次申请及其起始版本。"""
    key = UUID(task_id)
    rid = UUID(request_id) if request_id else None
    try:
        with get_sync_db() as db:
            attempt = db.get(TaskRound, rid) if rid else None
            if rid and (not attempt or attempt.task_id != key or attempt.status != TaskStatus.PENDING):
                return
            version = attempt.base_version if attempt else 0
            current = (
                Task.id == key, Task.active_request_id == rid, Task.report_version == version,
            )
            row = db.execute(
                update(Task)
                .where(*current, Task.status == TaskStatus.PENDING, Task.investigation.is_not(None))
                .values(
                    status=TaskStatus.RUNNING.value, updated_at=Task.updated_at,
                    run_started_at=func.now(), heartbeat_at=func.now(),
                )
                .returning(Task.prompt, Task.investigation, Task.result, Task.agent_logs, Task.updated_at)
            ).first()
            if row is None:
                return
            if attempt:
                attempt.status = TaskStatus.RUNNING.value
                history = db.scalars(
                    select(TaskRound.previous_report)
                    .where(TaskRound.task_id == key, TaskRound.status == TaskStatus.COMPLETED)
                    .order_by(TaskRound.base_version)
                ).all()
    except (OperationalError, InterfaceError, PoolTimeout):
        # 领取前不能写回失败状态，保留消息等待数据库恢复。每次重试仍须通过本轮 PENDING 校验。
        delay = get_exponential_backoff_interval(factor=3, retries=self.request.retries, maximum=60)
        raise self.retry(exc=RuntimeError("领取调查任务时数据库暂不可用"), countdown=delay) from None
    # 领取事务已经提交，等待 MCP 和模型响应时不占用数据库连接。
    running = (*current, Task.status == TaskStatus.RUNNING)
    stopped = Event()
    try:
        Thread(target=_heartbeat, args=(task_id, running, stopped), daemon=True).start()
        context = ToolContext.model_validate(row.investigation["snapshot"])
        log_agent_action(task_id, "Workflow", "开始仓库调查")
        if attempt:
            continuation = _continuation(row, attempt, history)
            result = asyncio.run(run_workflow(row.prompt, context, continuation=continuation))
            if result["stop_reason"] in HARD_STOPS:
                raise ValueError("续查未取得有效报告")
            for field in ("answer", "open_questions", "required_inputs", "collaboration", "diagnosis_update"):
                if field in result:
                    result[field] = _public_text(result[field], attempt.supplement)
            if not result["answer"].replace("[已省略原始材料]", "").replace("[已脱敏]", "").strip():
                raise ValueError("脱敏后没有可用结论")
        else:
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
        investigation = {"snapshot": row.investigation["snapshot"]}
        investigation.update({field: result[field] for field in summary})
        # 协作摘要仅含可公开的结论、理由和用量，旧报告没有此字段。
        if "collaboration" in result:
            investigation["collaboration"] = result["collaboration"]
        if attempt:
            investigation["previous_sources"] = continuation["previous_sources"]
            investigation["diagnosis_update"] = result["diagnosis_update"]
            previous = row.investigation.get("cumulative_usage") or row.investigation.get("usage", {})
            # 任一轮没有返回 Token 数，累计值也标记未知。等待用户的时间不计入调查耗时。
            investigation["cumulative_usage"] = {
                k: previous[k] + v if previous.get(k) is not None and v is not None else None
                for k, v in result["usage"].items()
            }
        with get_sync_db() as db:
            published = db.execute(
                update(Task).where(*running).values(
                    status=TaskStatus.COMPLETED.value,
                    run_started_at=None,
                    heartbeat_at=None,
                    result=result["answer"],
                    investigation=investigation,
                    agent_logs=logs,
                    report_version=version + 1,
                    active_request_id=None,
                )
            )
            if not published.rowcount:
                # 原请求已被回收，不能写入过期结果，也不能归档下一轮的报告。
                log_agent_action(task_id, "Workflow", "本轮已结束，忽略迟到的结果", "failed")
                return
            # 发布和归档在同一事务内完成，任何一方失败都不会覆盖旧版。
            if attempt:
                saved = db.get(TaskRound, rid)
                saved.previous_report = {
                    "result": row.result, "investigation": row.investigation,
                    "agent_logs": row.agent_logs, "updated_at": row.updated_at.isoformat(),
                }
                saved.status = TaskStatus.COMPLETED.value
                saved.supplement = None
                saved.finished_at = datetime.now(UTC)
    except Exception as exc:
        # 工具层已经重试临时错误。整单重跑会重复计费，外部异常原文也可能包含密钥。
        # MCP 异步上下文可能把单个异常包装多层，记录具体类型以便定位。
        while isinstance(exc, ExceptionGroup) and len(exc.exceptions) == 1:
            exc = exc.exceptions[0]
        error = f"仓库调查失败（{type(exc).__name__}）"
        with get_sync_db() as db:
            task = db.scalar(select(Task).where(*running).with_for_update())
            if task:
                fail_running_task(db, task, error)
        log_agent_action(task_id, "Workflow", error, "failed")
        raise RuntimeError(error) from None
    finally:
        stopped.set()
    log_agent_action(task_id, "Workflow", f"调查结束，记录 {len(logs)} 条工具反馈", "completed")
