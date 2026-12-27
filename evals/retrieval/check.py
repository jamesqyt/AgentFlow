"""复测公开上游示例。语义召回调用 Embedding，auto 还可能调用外部重排。"""

import argparse
from uuid import UUID

from src.rag.retriever import DocumentRetriever
from src.tools.schemas import ToolContext

SHA = "f86a629969dd67c3c9b3358c44df7183ac63a317"
# 每题用原文所在的文件和起始行定位。负例要求检索正常完成且结果为空。
TARGETS = {
    "任务暂停之后如何进行人工审批？": ("README.md", 67),
    "怎样提交一个新任务？": ("README.md", 43),
    "如何使用 Docker 启动项目？": ("README.md", 37),
    "如何配置大模型的密钥？": ("README.md", 29),
    "审批通过以后如何恢复工作流？": ("ARCHITECTURE.md", 43),
    "AWAITING_APPROVAL": ("ARCHITECTURE.md", 43),
    "/api/v1/tasks/{task_id}/approve": ("README.md", 67),
    "How to approve a task?": ("README.md", 67),
}
# 命中原片段还不够，抽取结果也要包含能够回答问题的连续原文。
EVIDENCE = {
    ("README.md", 67): (74, 76),
    ("README.md", 43): (48, 50),
    ("README.md", 37): (40, 40),
    ("README.md", 29): (32, 34),
    ("ARCHITECTURE.md", 43): (78, 80),
}
NEGATIVES = [
    "如何配置支付宝支付回调？",
    "怎样训练图像分类模型？",
    "如何处理人脸识别？",
    "怎么实现短信验证码登录？",
    "Docker 支付宝支付回调",
    "Redis Alipay payment callback",
    "/api/v1/tasks/{task_id}/refund",
    "nonexistent_workflow",
    "Redis 如何实现分布式支付锁？",
    "Celery 如何处理 RabbitMQ 死信队列？",
    "Docker 如何部署 Kubernetes 集群？",
    "LangGraph 如何实现支付宝退款审批？",
]


def evaluate(retriever, mode):
    ranks = []
    rejected = 0
    reranks = 0
    tokens = []
    vector_queries = 0
    embedding_calls = 0
    evidence = 0
    original_tokens = final_tokens = 0
    for question in [*TARGETS, *NEGATIVES]:
        result = retriever.search(question, mode)
        if result.status not in ("success", "empty"):
            raise RuntimeError(
                f"{question} 检索不完整，不能计入分数：{result.status} "
                f"{result.error_code or result.data['skipped']}"
            )
        vector_queries += (
            "vector" in result.data["candidates"] and result.data["cache"]["candidates"] == "miss"
        )
        embedding_calls += result.data["model_calls"]["embedding"]
        original_tokens += result.data["compression"]["original_tokens"]
        final_tokens += result.data["token_count"]
        stats = result.data["rerank"]
        if result.data["model_calls"]["rerank"]:
            reranks += 1
            if stats["total_tokens"] is not None:
                tokens.append(stats["total_tokens"])
        if question in TARGETS:
            matches = [(m["path"], m["start_line"]) for m in result.data["matches"]]
            expected = TARGETS[question]
            rank = matches.index(expected) + 1 if expected in matches else 0
            ranks.append(rank)
            if rank:
                a, b = EVIDENCE[expected]
                ranges = result.data["matches"][rank - 1]["selected_ranges"]
                evidence += any(r["start_line"] <= a and b <= r["end_line"] for r in ranges)
            print(question, rank or "未命中")
        else:
            rejected += result.status == "empty"
            if result.status != "empty":
                print("误召回", question)
    print(
        f"{mode}  Hit@1 {ranks.count(1)}/{len(ranks)}  Hit@3 {sum(map(bool, ranks))}/{len(ranks)}"
        f"  MRR@3 {sum(1 / r for r in ranks if r) / len(ranks):.3f}  正确拒绝 {rejected}/{len(NEGATIVES)}"
        f"  查询向量加载 {embedding_calls}  向量查询 {vector_queries}"
        f"  重排 {reranks}  重排用量 {sum(tokens) if len(tokens) == reranks else '未知'}"
        f"  证据保留 {evidence}/{len(ranks)}  同批上下文 {original_tokens} → {final_tokens}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository_id", type=UUID)
    modes = ("keyword", "vector", "hybrid", "auto")
    parser.add_argument("--mode", choices=modes)
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat 需要是正整数")
    retriever = DocumentRetriever(ToolContext(repository_id=args.repository_id, commit_sha=SHA))
    for mode in (args.mode,) if args.mode else modes:
        for _ in range(args.repeat):
            evaluate(retriever, mode)
