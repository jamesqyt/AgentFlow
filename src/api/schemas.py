"""仓库调查的请求与响应。"""

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from src.tools.schemas import ToolContext


class TaskCreate(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    prompt: str = Field(min_length=1, description="要在指定仓库版本中查证的问题")
    snapshot: ToolContext


class TaskCreateResponse(BaseModel):
    task_id: UUID
    status: str


class TaskSupplement(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    request_id: UUID = Field(description="本次请求的唯一标识，网络重试时复用")
    expected_version: int = Field(ge=1, strict=True, description="提交时看到的报告版本")
    content: str = Field(
        min_length=1, max_length=8000, pattern=r"^[^\x00]+$",
        description="已移除敏感信息的现场材料，如错误日志、运行环境或复现步骤",
    )


class SupplementStatus(BaseModel):
    request_id: UUID
    base_version: int
    status: str
    error: str | None


class SupplementResponse(SupplementStatus):
    task_id: UUID
    target_version: int


class TaskResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    prompt: str
    status: str
    result: str | None
    investigation: dict[str, Any] | None = None
    agent_logs: list[dict[str, Any]] | None
    created_at: datetime
    updated_at: datetime
    report_version: int = 0
    can_supplement: bool = False
    remaining_supplements: int = 0
    last_supplement: SupplementStatus | None = None
