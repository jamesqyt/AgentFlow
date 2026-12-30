"""OpenAI 兼容的批量向量接口。仅 Worker 真正发请求时才读取密钥。"""

import math
import os
from hashlib import sha256

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

DIMENSION = 1024
BATCH_SIZE = 10     # 表示最多提交10条文本


def embedding_hash(version: str, text: str) -> str:
    """建库复用与检索校验使用同一份模型版本和输入文本摘要。"""
    return sha256(f"{version}\n{text}".encode()).hexdigest()


def valid_vector(vector) -> bool:
    return (
        isinstance(vector, list)
        and len(vector) == DIMENSION
        and all(type(x) in (int, float) and math.isfinite(x) for x in vector)
        and any(vector)
    )


@retry(
    retry=retry_if_exception_type(httpx.TransportError),
    stop=stop_after_attempt(3),
    wait=wait_exponential(max=4),
    reraise=True,
)
def request(client: httpx.Client, method: str, url: str, **kwargs):
    """只重试网络异常、限流和服务端故障；不记录请求正文或凭据。"""
    response = client.request(method, url, **kwargs)
    if response.status_code in (408, 429) or response.status_code >= 500:
        raise httpx.TransportError("外部服务暂不可用")
    return response


class EmbeddingClient:
    def __init__(self):
        # 获取配置和初始化
        self.model = os.getenv("EMBED_MODEL_NAME", "text-embedding-v4").strip()
        self.url = os.getenv("EMBED_BASE_URL", "").strip().rstrip("/")
        if self.url and not self.url.endswith("/embeddings"):
            self.url += "/embeddings"   # 添加后缀
        identity = f"openai-compatible:{self.url}:{self.model}:{DIMENSION}"
        self.version = sha256(identity.encode()).hexdigest()[:16]       # 给模型生成版本标识；不同的模型语义空间是不一样的，不能修改

    def embed(self, texts: list[str], *, query_timeout: float | None = None) -> list[list[float]]:
        """按单批调用，批次之间由索引器保存进度。"""
        key = os.getenv("EMBED_API_KEY", "").strip()
        if not key or not self.model or not self.url:
            raise ValueError("缺少 Embedding 配置")
        if not 1 <= len(texts) <= BATCH_SIZE or any(not t.strip() for t in texts):
            raise ValueError("向量输入为空或超出批量上限")

        # 离线批处理允许重试，在线查询只尝试一次，给关键词降级留出时间。
        send = request if query_timeout is None else httpx.Client.request   # 构建请求客户端
        with httpx.Client(timeout=query_timeout if query_timeout is not None else 30) as client:
            response = send(    # 向模型发送对应的请求
                client,
                "POST",
                self.url,
                headers={"Authorization": f"Bearer {key}"},
                json={
                    "model": self.model,
                    "input": texts,
                    "dimensions": DIMENSION,
                    "encoding_format": "float",
                },
            )
            response.raise_for_status()
            rows = response.json()["data"]      # 返回的就是text对应的嵌入的向量

        # 服务可能打乱返回顺序，先校验index再还原输入与向量的对应关系。
        vectors = [None] * len(texts)
        for row in rows:
            i = row["index"]    # 这里的 index 是表示本次 API 请求中的文本序号
            if (
                type(i) is not int
                or not 0 <= i < len(texts)
                or vectors[i] is not None
                or not valid_vector(row["embedding"])
            ):
                raise ValueError("向量顺序或数值异常")
            # 重新恢复顺序，文本序号和文本对齐
            vectors[i] = row["embedding"]
        if None in vectors:
            raise ValueError("返回向量数量不足")
        return vectors
