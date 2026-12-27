"""调用配置的重排模型，只提交问题和文档文本。"""

import os

import httpx

RERANK_LIMIT = 8    # 最多8个候选文本参与重排


def rerank(query: str, documents: list[str], timeout: float) -> tuple[list[float], int | None]:
    """按输入顺序返回相关性分数，调用方保留原始证据及来源。"""
    key = os.getenv("RERANK_API_KEY", "").strip()
    model = os.getenv("RERANK_MODEL_NAME", "").strip()
    url = os.getenv("RERANK_BASE_URL", "").strip()
    if not key or not model or not url:
        raise ValueError("缺少 Rerank 配置")
    if (
        not 2 <= len(documents) <= RERANK_LIMIT
        or not query.strip()
        or not all(d.strip() for d in documents)
    ):
        raise ValueError(f"请提供问题和 2 到 {RERANK_LIMIT} 条非空候选")

    with httpx.Client(timeout=timeout) as client:
        response = client.post(     # 调用外部API
            url,
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": model,
                "query": query,
                "documents": documents,
                "top_n": len(documents),
                "return_documents": False,
            },
        )
        response.raise_for_status()
        body = response.json()

    # 服务通常按分数返回，必须按 index 映射回请求。拒绝部分响应，避免分数错配。
    rows = body.get("results") if isinstance(body, dict) else None
    if not isinstance(rows, list) or len(rows) != len(documents):
        raise ValueError("重排结果数量不匹配")
    scores = {}
    # 重新建立对应关系
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("无效的重排记录")
        index, score = row.get("index"), row.get("relevance_score")
        if type(index) is not int or not 0 <= index < len(documents) or index in scores:
            raise ValueError("重排结果索引无效")
        if type(score) not in (float, int) or not 0 <= score <= 1:
            raise ValueError("重排分数无效")
        scores[index] = float(score)
    usage = body.get("usage")
    tokens = usage.get("total_tokens") if isinstance(usage, dict) else None
    return [scores[i] for i in range(len(documents))], (
        tokens if type(tokens) is int and tokens >= 0 else None
    )
