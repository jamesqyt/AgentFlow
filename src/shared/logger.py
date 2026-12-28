"""记录脱敏的任务事件，统一写到项目 logs 目录。"""

import json
import logging
from datetime import UTC, datetime
from pathlib import Path

logger = logging.getLogger("agent_activity")


def log_agent_action(task_id: str, agent_name: str, action_details: str, status: str = "running"):
    """仅在 Worker 实际写日志时创建目录，避免导入 API 时打开文件。"""
    if not logger.handlers:
        directory = Path(__file__).resolve().parents[2] / "logs"
        try:
            directory.mkdir(parents=True, exist_ok=True)
            logger.addHandler(
                logging.FileHandler(directory / "agent_activity.log", encoding="utf-8")
            )
        except OSError:
            # 日志卷不可写时仍可在 Worker 控制台查看事件。
            logger.addHandler(logging.StreamHandler())
        logger.setLevel(logging.INFO)
    logger.info(
        json.dumps(
            {
                "timestamp": datetime.now(UTC).isoformat(),
                "task_id": task_id,
                "agent_name": agent_name,
                "action_details": action_details,
                "status": status,
            },
            ensure_ascii=False,
        )
    )
