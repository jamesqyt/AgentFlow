"""用真实模型运行 Step 06 的 A 组开发题，逐题保存可供人工核验的结果。"""

import argparse
import asyncio
import json
import os
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit
from uuid import UUID

from evals.repository.check import REV
from src.agents.research_agent import TOOL_LIMIT
from src.agents.workflow import run_workflow
from src.tools.manager import ALLOWED
from src.tools.schemas import ToolContext

DEV = Path(__file__).with_name("dev.jsonl")
SOURCE_FIELDS = ("path", "start_line", "end_line", "url", "call_id", "label")
STEP_FIELDS = ("tool", "call_id", "kind", "status", "attempts", "latency_ms", "error_code")
RESULT_FIELDS = {
    "COMPLETED": {
        "answer",
        "sources",
        "steps",
        "usage",
        "open_questions",
        "required_inputs",
        "stop_reason",
    },
    "FAILED": {"error_type"},
}
USAGE_FIELDS = (
    "model_calls",
    "tool_requests",
    "tool_executions",
    "tool_attempts",
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "duration_ms",
)


def configuration(context: ToolContext, workers: int) -> dict:
    model = (os.getenv("LLM_MODEL") or os.getenv("LLM_MODEL_NAME") or "").strip()
    if not model:
        raise ValueError("请先配置 LLM_MODEL 或 LLM_MODEL_NAME")
    # 题目或调查逻辑改变后不能继续往旧实验追加。只记录文件摘要，不保存代码和服务凭证。
    root = Path(__file__).resolve().parents[2] / "src"
    files = [DEV, Path(__file__), *sorted(root.rglob("*.py"))]
    revision = sha256()
    for path in files:
        revision.update(path.read_bytes() + b"\0")
    # 同名模型可能指向不同服务。去掉账号、查询参数等，只把服务地址计入摘要。
    for url in (
        os.getenv("LLM_BASE_URL") or os.getenv("OPENAI_BASE_URL", ""),
        os.getenv("EMBED_BASE_URL", ""),
        os.getenv("RERANK_BASE_URL", ""),
    ):
        endpoint = urlsplit(url.strip())
        revision.update(
            str((endpoint.scheme, endpoint.hostname, endpoint.port, endpoint.path)).encode()
        )
    return {
        "group": "A",
        "mode": "live",
        "split": "dev",
        "workers": workers,
        "snapshot": context.model_dump(mode="json"),
        "model": model,
        "temperature": 0,
        "embedding_model": os.getenv("EMBED_MODEL_NAME"),
        "rerank_model": os.getenv("RERANK_MODEL_NAME"),
        "min_vector_score": os.getenv("RAG_MIN_VECTOR_SCORE", "0.40"),
        "tools": sorted(ALLOWED),
        "tool_limit": TOOL_LIMIT,
        "model_limit": TOOL_LIMIT + 1,
        "revision": revision.hexdigest(),
    }


def read_progress(stream, config: dict, questions: dict) -> dict:
    """先校验全部旧行，遇到截断、重复或配置不一致时，保留原文件并停止。"""
    stream.seek(0)
    statuses = {}
    for number, line in enumerate(stream, 1):
        try:
            row = json.loads(line)
            key, status = row["id"], row["status"]
            if (
                not line.endswith("\n")
                or row["config"] != config
                or key in statuses
                or row["question"] != questions[key]
                or not RESULT_FIELDS[status].issubset(row)
            ):
                raise ValueError
        except (KeyError, TypeError, ValueError):
            raise ValueError(
                f"第 {number} 行记录不完整、重复或配置不同，请检查或换用新文件"
            ) from None
        statuses[key] = status
    return statuses


async def run(repository_id: UUID, output: Path, workers: int = 2) -> int:
    if workers not in (1, 2, 3):
        raise ValueError("并发数必须为 1、2 或 3")
    context = ToolContext(repository_id=repository_id, commit_sha=REV)
    config = configuration(context, workers)
    cases = [json.loads(line) for line in DEV.read_text(encoding="utf-8").splitlines()]
    questions = {case["id"]: case["question"] for case in cases}
    if len(cases) != 12 or len(questions) != 12 or not all(q.strip() for q in questions.values()):
        raise ValueError("开发集应有 12 道题，题号不能重复，问题不能为空")
    if output.resolve().parent == DEV.resolve().parent:
        raise ValueError("请将结果写到题库目录之外")

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a+", encoding="utf-8") as stream:
        if os.name == "posix":
            # Worker 容器内避免两个评测进程同时请求同一批题。
            import fcntl

            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        statuses = read_progress(stream, config, questions)
        limit = asyncio.Semaphore(workers)

        async def investigate(key: str, question: str):
            row = {"id": key, "question": question, "config": config}
            try:
                # 仅问题进入调查，不向模型提供题号、参考证据或评分规则。
                async with limit:
                    result = await run_workflow(question, context)
                row.update(
                    status="COMPLETED",
                    answer=result["answer"],
                    open_questions=result["open_questions"],
                    required_inputs=result["required_inputs"],
                    stop_reason=result["stop_reason"],
                    sources=[{k: s[k] for k in SOURCE_FIELDS if k in s} for s in result["sources"]],
                    steps=[{k: s[k] for k in STEP_FIELDS if k in s} for s in result["steps"]],
                    usage={k: result["usage"].get(k) for k in USAGE_FIELDS},
                )
            except Exception as exc:
                # 错误正文可能包含供应商请求或密钥，失败也留一行且不自动重跑。
                while isinstance(exc, ExceptionGroup) and len(exc.exceptions) == 1:
                    exc = exc.exceptions[0]
                row.update(status="FAILED", error_type=type(exc).__name__)

            # 写入和刷新之间没有 await，多个协程不会交错写同一行。
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            statuses[key] = row["status"]
            print(f"{len(statuses)}/12 {key} {row['status']}", flush=True)

        async with asyncio.TaskGroup() as group:
            for key, question in questions.items():
                if key not in statuses:
                    group.create_task(investigate(key, question))
    return sum(status == "FAILED" for status in statuses.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository_id", type=UUID, help="已导入基线提交的仓库 ID")
    parser.add_argument(
        "--output", type=Path, required=True, help="逐题 JSONL 文件，相同配置可续跑"
    )
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=2, help="并发调查数")
    try:
        failed = asyncio.run(run(**vars(parser.parse_args())))
    except ValueError as error:
        parser.error(str(error))
    except OSError as error:
        parser.error(f"无法读写评测文件（{type(error).__name__}）")
    print(f"开发集共 12 题，运行失败 {failed} 题。答案仍需逐条核验。")
    raise SystemExit(int(failed > 0))
