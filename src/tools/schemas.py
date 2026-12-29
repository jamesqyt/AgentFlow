"""任务上下文与统一的工具返回类型。"""

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class ToolContext(BaseModel):
    """每次调查只绑定一个仓库快照，模型不能通过参数切换版本。"""

    model_config = ConfigDict(frozen=True, extra="forbid")
    repository_id: UUID
    commit_sha: str = Field(pattern="^[0-9a-f]{40}$")


class ToolExecutionResult(BaseModel):
    """业务层统一工具的返回结果。只有成功读取的数据才可以作为后续证据。"""

    tool_name: str
    status: Literal["success", "empty", "partial", "error"]
    data: dict | None = None
    error_code: str | None = None
    error_message: str | None = None
    truncated: bool = False
    retryable: bool = False
    latency_ms: float = 0
    attempts: int = 1

    @classmethod
    def from_data(cls, name: str, data: dict):
        # 未能解析部分文件时，不能把空列表解释成“仓库中没有这个符号”。
        truncated = bool(data.get("truncated"))
        if truncated or data.get("skipped"):
            status = "partial"
        elif data.get("matches") == [] or data.get("files") == [] or data.get("results") == []:
            status = "empty"
        else:
            status = "success"
        # 调用当前类（cls）的构造函数来创建一个新实例，并把返回
        return cls(tool_name=name, status=status, data=data, truncated=truncated)

    @classmethod
    def failure(
        cls, name: str, code: str, message: str, retryable: bool = False, *, attempts: int = 1
    ):
        return cls(
            tool_name=name,
            status="error",
            error_code=code,
            error_message=message,
            retryable=retryable,
            attempts=attempts,
        )
