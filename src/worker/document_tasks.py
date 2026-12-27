"""独立投递索引任务，失败不改变仓库的可用状态。"""

import logging
from uuid import UUID

import httpx

from src.rag.indexer import RETIRE_SECONDS, build_index, fail_index, prune_indexes
from src.worker.celery_app import celery_app


@celery_app.task(bind=True, max_retries=2)
def prune_document_indexes(self, index_id: str):
    try:
        prune_indexes(UUID(index_id))
    except Exception as exc:
        error = RuntimeError("旧索引清理失败：" + type(exc).__name__)
        raise self.retry(exc=error, countdown=RETIRE_SECONDS) from None


@celery_app.task
def build_document_index(index_id: str):
    key = UUID(index_id)
    try:
        replaced = build_index(key)
    except Exception as exc:
        # 外部响应可能包含凭据、文件内容等，不直接写入 API 或任务结果。
        message = "索引构建失败：" + type(exc).__name__
        if isinstance(exc, httpx.HTTPStatusError):
            message += f" HTTP {exc.response.status_code}"
        fail_index(key, "BUILDING", message)
        raise RuntimeError(message) from None
    if replaced:
        # 发布已提交。投递失败时由下次成功重建补清，不将已发布的索引标为失败。
        try:
            prune_document_indexes.apply_async(args=[index_id], countdown=RETIRE_SECONDS, retry=False)
        except Exception:
            logging.getLogger(__name__).warning("索引 %s 已发布，旧索引清理任务未入队", index_id)


def enqueue_index(index_id: UUID) -> bool:
    """调用方必须先提交数据库事务，确保 Worker 能看到 PENDING 记录。"""
    try:
        build_document_index.apply_async(args=[str(index_id)], retry=False)
    except Exception:
        fail_index(index_id, "PENDING", "索引队列不可用")
        return False
    return True
