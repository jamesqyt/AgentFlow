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
