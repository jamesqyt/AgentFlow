"""Replay step 01 against the original Git snapshot in a networkless container."""

import asyncio
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from uuid import UUID

REV = "4842c3478033543b68873f68f5e5205f50eba755"
QUESTION = "项目里的 search_general 会联网检索网页吗？"
ROOT = Path(__file__).resolve().parents[1]


def replay():
    import logging
    logging.disable(logging.INFO)
    import src.agents.tools as tools
    import src.agents.writing_agent as writing
    from tenacity import wait_none

    import src.agents.research_agent as research
    import src.agents.workflow as graph
    import src.api.routes.tasks as routes
    import src.worker.celery_app as worker

    assert graph.__file__.startswith("/baseline/source.zip/")
    cases = []
    for index, (name, approved, fail) in enumerate([
        ("approve", True, False),
        ("reject", False, False),
        ("research_failure_then_approve", True, True),
    ], 1):
        task_id = UUID(int=index)
        history = []
        row = SimpleNamespace(status="PENDING", result=None)

        def update(_, status, result=None, *, row=row, history=history):
            row.status = status.value
            row.result = result
            history.append(row.status)

        async def api_update(db, key, status, *, update=update):
            update(key, status)

        def respond(prompt, *, fail=fail):
            if fail:
                raise TimeoutError("simulated timeout")
            return SimpleNamespace(content="模拟调查结果，未提供仓库源码。")

        plan = json.dumps({"topics": ["search_general"], "task_type": "summary"})
        draft = "模拟肯定答复：search_general 会直接搜索网页。"
        with (
            patch.object(research, "get_llm") as planner,
            patch.object(tools, "get_llm") as model,
            patch.object(writing, "get_llm") as writer,
            patch.object(research.research_with_retry.retry, "wait", wait_none()),
            patch.object(research, "save_to_workspace") as saved,
            patch.object(graph, "delete_workspace") as cleanup,
            patch.object(worker, "_update_task_db", side_effect=update),
            patch.object(worker, "_append_log"),
            patch.object(routes, "get_task", return_value=row),
            patch.object(routes, "update_task_status", side_effect=api_update),
            patch.object(routes.resume_workflow, "delay") as enqueue,
        ):
            planner.return_value.invoke.return_value.content = plan
            model.return_value.invoke.side_effect = respond
            writer.return_value.invoke.return_value.content = draft
            paused = worker.execute_workflow.run(str(task_id), QUESTION)
            assert paused["status"] == row.status == "AWAITING_APPROVAL"
            assert paused["interrupt"]["draft"] == draft
            findings = saved.call_args.args[1]["research_results"]
            prompt = writer.return_value.invoke.call_args.args[0]
            assert findings["search_general"] in prompt
            assert model.return_value.invoke.call_count == (3 if fail else 1)
            assert ("Research failed:" in prompt) == fail
            decision = routes.TaskApprove(approved=approved)
            response = asyncio.run(routes.approve_task(task_id, decision, db=None))
            if approved:
                enqueue.assert_called_once_with(str(task_id), True, "")
                worker.resume_workflow.run(*enqueue.call_args.args)
                assert row.status == "COMPLETED" and row.result == draft
            else:
                enqueue.assert_not_called()
                assert row.status == "FAILED" and row.result is None
            assert cleanup.call_count == int(approved)
            cases.append({
                "case": name, "statuses": history, "research": findings,
                "research_calls": model.return_value.invoke.call_count,
                "draft": paused["interrupt"]["draft"], "approval_response": response.status,
                "resume_calls": enqueue.call_count, "cleanup_calls": cleanup.call_count,
                "result": row.result,
            })
    return {"commit": REV, "mode": "offline_mock", "question": QUESTION, "cases": cases}


def main():
    # Compose 默认用项目目录命名镜像，直接读取当前 Worker 使用的镜像 ID。
    images = subprocess.check_output(
        ["docker", "compose", "images", "-q", "worker"], cwd=ROOT, text=True,
    ).splitlines()
    if not images:
        raise SystemExit("请先在项目根目录执行 docker compose up -d --build")
    image = images[0]
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        snapshot = Path(folder)
        subprocess.run(["git", "archive", "--format=zip", "-o",
                        str(snapshot / "source.zip"), REV, "src"], cwd=ROOT, check=True)
        (snapshot / "run.py").write_bytes(Path(__file__).read_bytes())
        data = subprocess.check_output([
            "docker", "run", "--rm", "--pull=never", "--network=none",
            "--mount", f"type=bind,source={snapshot},target=/baseline,readonly",
            "-e", "PYTHONPATH=/baseline/source.zip", image, "python", "/baseline/run.py", "--inside",
        ], timeout=90)
    report = json.loads(data.decode().splitlines()[-1])
    output = ROOT / "docs" / "baseline" / "step01.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    if sys.argv[1:] == ["--inside"]:
        print(json.dumps(replay()))
    else:
        main()
