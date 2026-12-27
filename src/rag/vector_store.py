"""Qdrant 只保存向量和定位字段，正文由 PostgreSQL 管理。"""

import math
from uuid import NAMESPACE_URL, UUID, uuid5

import httpx

from src.rag.embeddings import DIMENSION, request, valid_vector


def point_id(index_id, chunk_id) -> str:
    return str(uuid5(NAMESPACE_URL, f"{index_id}:{chunk_id}"))


class VectorStore:
    def __init__(self, client: httpx.Client, collection: str):
        self.client = client
        self.path = f"/collections/{collection}"

    def ensure_collection(self):
        """ 确保目标 Qdrant 集合已存在、配置匹配，并建好过滤索引"""
        response = request(self.client, "GET", self.path)      # 向Qdant发送GET请求，返回响应对象
        if response.status_code == 404:
            created = request(      # 不存在就是发起创建请求
                self.client,
                "PUT",
                self.path,
                json={
                    "vectors":
                      {"size": DIMENSION,
                       "distance": "Cosine"}    # 距离使用余弦相似度
                    },
            )
            # 另一个 Worker 可能刚刚创建了同名集合。
            if created.status_code != 409:
                created.raise_for_status()

            # 创建之后再GET一次
            response = request(self.client, "GET", self.path)
        response.raise_for_status()     # 确保最终拿到的集合查询响应是 2xx 成功状态，否则抛 HTTP 异常。
        # 从返回值中得到向量字典
        vectors = response.json()["result"]["config"]["params"]["vectors"]
        # 检验字段
        if vectors["size"] != DIMENSION or vectors["distance"] != "Cosine":
            raise ValueError("向量集合配置不匹配")

        for field in ("repository_id", "commit_sha", "index_id"):
            if field not in response.json()["result"]["payload_schema"]:    # 查看是不是有缺失的字段
                request(        # 不存在就是重新调用创建一个
                    self.client,
                    "PUT",
                    self.path + "/index?wait=true",
                    json={"field_name": field, "field_schema": "keyword"},
                ).raise_for_status()

    def reuse(self, repository_id, candidates):
        if not candidates:
            return {}
        response = request(
            self.client,
            "POST",
            self.path + "/points",
            json={"ids": list(candidates), "with_payload": True, "with_vector": True},
        )
        response.raise_for_status()
        found = {}
        for point in response.json()["result"]:
            payload = point["payload"]
            key = candidates.get(point["id"])
            if (
                key
                and payload.get("repository_id") == str(repository_id)
                and payload.get("embedding_hash") == key
                and valid_vector(point.get("vector"))
            ):
                found[key] = point["vector"]
        return found

    def upsert(self, index, records, vectors):
        points = []     # Qdant中的向量数据点，包含：标识、向量、附加的结构化数据
        for record in records:
            payload = {         # 附加的结构化数据，这是身份信息
                "repository_id": str(index.repository_id),
                "commit_sha": index.commit_sha,
                "index_id": str(index.id),
                "chunk_id": str(record.chunk_id),
                "embedding_hash": record.embedding_hash,
            }
            points.append(
                {
                    "id": point_id(index.id, record.chunk_id),
                    "payload": payload,
                    "vector": vectors[record.embedding_hash],
                }
            )
        response = request(
            self.client, "PUT",
            self.path + "/points?wait=true",
            json={"points": points}
        )
        response.raise_for_status()
        if response.json()["result"]["status"] != "completed":
            raise ValueError("向量写入未完成")

    @staticmethod
    def _scope(index):
        return {
            "repository_id": str(index.repository_id),
            "commit_sha": index.commit_sha,
            "index_id": str(index.id),
        }

    @staticmethod
    def _filter(scope):
        """查询、计数和删除使用同一套批次隔离条件。"""
        return {"must": [{"key": k, "match": {"value": v}} for k, v in scope.items()]}

    def search(self, index, vector, threshold: float, limit: int = 20):
        """先限制快照范围，再验证返回记录的批次和确定性 ID。"""
        scope = self._scope(index)  # 得到用来过滤的字段
        response = self.client.request(     # 构建查询请求
            "POST",
            self.path + "/points/query",
            json={
                "query": vector,    # 用户问题
                "filter": self._filter(scope),
                "score_threshold": threshold,   # 最低相似度阈值
                "with_payload": True,   # 返回身份信息
                "with_vector": False,   # 是否返回完整向量
                "limit": limit,     # 最多返回多少条候选记录
            },
        )
        response.raise_for_status()     # 有错误就会爆出http对应的异常

        hits = {}
        for point in response.json()["result"]["points"]:
            payload = point["payload"]
            key = UUID(payload["chunk_id"])
            if any(payload[k] != v for k, v in scope.items()) or point["id"] != point_id(
                index.id, key
            ):
                raise ValueError("向量结果与当前快照不一致")
            score = float(point["score"])
            if not math.isfinite(score) or key in hits:
                raise ValueError("无效向量评分或重复结果")
            if score >= threshold:
                # 组织结果
                hits[key] = (score, payload["embedding_hash"])
        return hits

    def count(self, index):
        response = request(
            self.client,
            "POST",
            self.path + "/points/count",
            json={"filter": self._filter(self._scope(index)), "exact": True},
        )
        response.raise_for_status()
        return response.json()["result"]["count"]

    def delete(self, index):
        """只清理指定仓库、提交和批次的向量，重复执行同一过滤条件是安全的。"""
        response = request(
            self.client, "POST", self.path + "/points/delete?wait=true",
            json={"filter": self._filter(self._scope(index))},
        )
        response.raise_for_status()
        if response.json()["result"]["status"] != "completed":
            raise ValueError("向量清理未完成")
