"""片段原文用于核对证据，检索时只补充有语义的上下文。"""

import json
from functools import cached_property
from uuid import NAMESPACE_URL, UUID, uuid5

from pydantic import BaseModel, Field, computed_field


class DocumentChunk(BaseModel):
    """ 拆分后可检索的文档块"""
    # 身份信息
    repository_id: UUID
    commit_sha: str
    # 定位信息
    path: str
    heading_path: list[str]
    start_line: int
    end_line: int
    # 文本信息
    content: str    # 可回查原始文档片段
    prefix: str     # 看作是上下文信息
    body: str  # 与原文逐行对齐，清洗掉的标题、导航保留空行占位
    layout: list[tuple[int, int, str]]  # 片段内的块起点、终点（不含）、Markdown 类型
    # 管理信息
    content_hash: str
    token_count: int
    index_version: str

    @computed_field
    @cached_property
    def chunk_id(self) -> UUID:
        """把快照、原文位置和清洗结构绑定在一起，读取时可直接核对入库记录。"""
        identity = [
            str(self.repository_id), self.commit_sha, self.path, self.start_line, self.end_line,
            self.index_version, self.content_hash, self.heading_path, self.prefix, self.body,
            self.layout, self.token_count,
        ]
        return uuid5(NAMESPACE_URL, json.dumps(identity, ensure_ascii=False))

    def retrieval_text(self) -> str:
        """只在拼接模型输入时去掉首尾占位行，保持原有向量输入不变。"""
        return self.prefix + self.body.strip("\n")

    def metadata(self) -> dict:
        return self.model_dump(mode="json", exclude={"content", "prefix", "body", "layout"})


class ProcessingResult(BaseModel):
    """ 分块检索处理的返回结果"""
    chunks: list[DocumentChunk] = Field(default_factory=list)
    skipped: list[dict] = Field(default_factory=list)
    files_found: int = 0
    files_processed: int = 0
    raw_tokens: int = 0

    @property
    def stats(self) -> dict:
        counts = [chunk.token_count for chunk in self.chunks]
        return {
            "files_found": self.files_found,
            "files_processed": self.files_processed,
            "skipped": len(self.skipped),
            "chunks": len(counts),
            "total_tokens": sum(counts),
            "raw_tokens": self.raw_tokens,
            "min_tokens": min(counts, default=0),
            "max_tokens": max(counts, default=0),
            "average_tokens": round(sum(counts) / len(counts), 1) if counts else 0,
            "duplicate_chunks": len(counts) - len({c.content_hash for c in self.chunks}),
        }
