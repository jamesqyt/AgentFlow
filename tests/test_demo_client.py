"""验证客户端能区分报告版本与某一次补充的执行状态。"""

import json
import sys
from argparse import Namespace
from io import StringIO
from uuid import uuid4

import httpx
import pytest

from scripts import demo_client


def test_supplement_and_replay(monkeypatch, capsys):
    task_id, request_id = str(uuid4()), str(uuid4())
    path = f"/api/v1/tasks/{task_id}"
    args = ["demo", "--task-id", task_id, "--version", "1", "--supplement", "-"]
    args.extend(["--request-id", request_id])
    report = {
        "status": "COMPLETED",
        "report_version": 2,
        "remaining_supplements": 2,
        "can_supplement": True,
        "result": "检查任务 ID",
        "last_supplement": {"request_id": request_id, "status": "COMPLETED"},
        "investigation": {
            "required_inputs": ["进程启动时间"],
            "usage": {"model_calls": 3, "total_tokens": 123},
            "cumulative_usage": {"model_calls": 6, "total_tokens": None},
            "diagnosis_update": {
                "base_version": 1,
                "observation_summary": "两次任务 ID 不同",
                "change_reason": "优先核对恢复参数",
            },
            "previous_sources": [{"version": 1, "path": "app.py", "start_line": 1, "end_line": 3}],
        },
    }
    calls = []

    def handle(request):
        calls.append((request.method, request.url.path, request.url.query))
        if request.method == "POST":
            assert request.url.path == f"{path}/supplements"
            assert json.loads(request.content) == {
                "expected_version": 1,
                "request_id": request_id,
                "content": "first=A second=B",
            }
            status = "PENDING" if len(calls) == 1 else "COMPLETED"
            return httpx.Response(202, json={"status": status, "target_version": 2})
        if len(calls) == 2:
            return httpx.Response(
                200,
                json={
                    "status": "RUNNING",
                    "last_supplement": {"request_id": request_id, "status": "RUNNING"},
                },
            )
        if request.url.query:
            return httpx.Response(200, json={**report, "can_supplement": False})
        return httpx.Response(200, json=report)

    client = httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **kw: client(transport=httpx.MockTransport(handle), **kw)
    )
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(demo_client.time, "sleep", lambda _: None)
    for expected in ("还可补充 2 次", "只读"):
        monkeypatch.setattr(sys, "stdin", StringIO("first=A second=B\n"))
        demo_client.main()
        output = capsys.readouterr().out
        assert "报告 V2" in output and expected in output
        assert ("请补充 进程启动时间" in output) == (expected != "只读")
        assert "两次任务 ID 不同" in output and "优先核对恢复参数" in output
        assert "本轮模型调用 3 次" in output and "累计模型调用 6 次" in output
        assert "[历史 V1] app.py" in output and "first=A" not in output
    assert calls[-1] == ("GET", path, b"version=2")


def test_final_report_does_not_ask_for_more_material(monkeypatch, capsys):
    task = {
        "status": "COMPLETED",
        "report_version": 4,
        "can_supplement": False,
        "remaining_supplements": 0,
        "result": "仍缺现场证据。",
        "investigation": {"stop_reason": "NEEDS_USER_INPUT", "required_inputs": ["进程启动时间"]},
    }
    monkeypatch.setattr(sys, "argv", ["demo", "--task-id", str(uuid4())])
    monkeypatch.setattr(demo_client, "get_report", lambda client, args: task)
    demo_client.main()
    output = capsys.readouterr().out
    assert "报告 V4，只读" in output and "NEEDS_USER_INPUT" in output
    assert "建议进一步核实 进程启动时间" in output and "请补充" not in output


def test_failed_supplement_is_not_a_success(tmp_path, capsys):
    file = tmp_path / "detail.txt"
    file.write_text("运行日志", encoding="utf-8-sig")
    args = Namespace(task_id=uuid4(), version=1, supplement=str(file), request_id=uuid4())

    def handle(request):
        if request.method == "POST":
            assert json.loads(request.content)["content"] == "运行日志"
            return httpx.Response(202, json={"status": "PENDING"})
        return httpx.Response(
            200,
            json={
                "status": "COMPLETED",
                "report_version": 1,
                "last_supplement": {"request_id": str(args.request_id), "status": "FAILED"},
            },
        )

    with (
        httpx.Client(base_url="http://test", transport=httpx.MockTransport(handle)) as client,
        pytest.raises(SystemExit, match="补充失败，V1"),
    ):
        demo_client.get_report(client, args)
    assert str(args.request_id) in capsys.readouterr().out


@pytest.mark.parametrize("content", ["  ", "x" * 8001])
def test_invalid_material(monkeypatch, content):
    monkeypatch.setattr(sys, "stdin", StringIO(content))
    with pytest.raises(SystemExit, match="8000"):
        demo_client.read_supplement("-")
