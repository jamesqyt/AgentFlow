"""通过 HTTP 发起仓库调查、补充脱敏材料或查询已发布的报告。"""

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path
from uuid import UUID, uuid4

import httpx


def show_summary(info: dict, *, can_supplement: bool = True):
    """HTTP 和直接调查共用输出。旧任务没有调查摘要时只展示原有回答和来源。"""
    if update := info.get("diagnosis_update"):
        print("本次材料摘要", update["observation_summary"])
        print(f"相对 V{update['base_version']} 的判断依据", update["change_reason"])
    collaboration = info.get("collaboration") or {}
    if route := collaboration.get("route"):
        print("路由", route["decision"], route["reason"])
    if review := collaboration.get("review"):
        print("复核", review["verdict"], review["reason"])
        if collaboration.get("follow_up"):
            print("已定向补查", review.get("follow_up_question") or "")
    if reason := info.get("stop_reason"):
        print("停止原因", reason)
    for question in info.get("open_questions", []):
        print("待确认", question)
    for item in info.get("required_inputs", []):
        print("请补充" if can_supplement else "建议进一步核实", item)
    for key, label in (("usage", "本轮"), ("cumulative_usage", "累计")):
        if not (usage := info.get(key)):
            continue
        counts = defaultdict(lambda: "未知")
        counts.update({name: value for name, value in usage.items() if value is not None})
        print(
            f"{label}模型调用 {counts['model_calls']} 次，工具申请 {counts['tool_requests']} 次，"
            f"实际执行 {counts['tool_executions']} 次，含重试共尝试 {counts['tool_attempts']} 次，"
            f"总 Token {counts['total_tokens']}，耗时 {counts['duration_ms']} ms"
        )


def read_supplement(filename: str) -> str:
    """从 UTF-8 文件或标准输入读取，避免把日志正文放进命令行。"""
    try:
        if filename == "-":
            content = sys.stdin.read(8001)
        else:
            with Path(filename).open(encoding="utf-8-sig") as file:
                content = file.read(8001)
    except (OSError, UnicodeError) as exc:
        raise SystemExit("请检查材料文件路径和 UTF-8 编码") from exc
    if not content.strip() or len(content) > 8000:
        raise SystemExit("补充材料不能为空，最多 8000 个字符")
    return content.strip()


def get_report(client: httpx.Client, args: argparse.Namespace) -> dict:
    version = args.version
    request_id = None
    if args.task_id:
        path = f"/api/v1/tasks/{args.task_id}"
    else:
        payload = {
            "prompt": args.prompt,
            "snapshot": {"repository_id": args.repository_id, "commit_sha": args.commit_sha},
        }
        created = client.post("/api/v1/tasks", json=payload).raise_for_status().json()
        path = f"/api/v1/tasks/{created['task_id']}"
        print(f"任务 {created['status']}，可随时查询 {client.base_url.join(path)}")

    if args.supplement:
        request_id = str(args.request_id or uuid4())
        payload = {
            "expected_version": version,
            "request_id": request_id,
            "content": read_supplement(args.supplement),
        }
        print(
            f"补充请求 {request_id}，网络中断时请用相同材料、版本和 --request-id 重试", flush=True
        )
        receipt = client.post(f"{path}/supplements", json=payload).raise_for_status().json()
        if receipt["status"] == "FAILED":
            raise SystemExit(f"补充失败，原报告仍可查询。{receipt.get('error') or ''}")
        # 重放已成功的请求时，直接展示当时生成的版本，即使之后又有新报告。
        version = receipt["target_version"] if receipt["status"] == "COMPLETED" else None

    status = None
    while True:
        task = (
            client.get(path, params={"version": version} if version else {})
            .raise_for_status()
            .json()
        )
        last = task.get("last_supplement") or {}
        if request_id and not version and last.get("request_id") != request_id:
            raise SystemExit("已有其他补充请求，请使用原 --request-id 重试以核对结果")
        if last.get("status") == "FAILED" and not version:
            message = f"补充失败，V{task['report_version']} 仍可查询。{last.get('error') or ''}"
            if request_id:
                raise SystemExit(message)
            print(message)
        if task["status"] not in ("PENDING", "RUNNING"):
            return task
        if task["status"] != status:
            status = task["status"]
            print(status)
        time.sleep(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository_id", nargs="?", help="已导入仓库的 UUID")
    parser.add_argument("commit_sha", nargs="?", help="已登记的完整 40 位提交 SHA")
    parser.add_argument("prompt", nargs="?", help="关于该版本的问题")
    parser.add_argument("--task-id", type=UUID, help="查询或补充已有任务")
    parser.add_argument(
        "--version", type=int, choices=range(1, 5), help="查询版本或补充所依据的版本"
    )
    parser.add_argument("--supplement", help="脱敏材料文件路径，- 表示从标准输入读取")
    parser.add_argument("--request-id", type=UUID, help="重试同一次补充时使用原请求 UUID")
    parser.add_argument("--base-url", default="http://localhost:8000", help="API 服务地址")
    args = parser.parse_args()
    if args.task_id and args.repository_id:
        parser.error("查询或补充已有任务时，只需提供 --task-id 和相关选项")
    if not args.task_id and (not args.prompt or args.version):
        parser.error("新任务需要 repository_id commit_sha prompt，查询已有报告请使用 --task-id")
    if args.supplement and not args.version:
        parser.error("补充材料时请用 --version 指定已查看的报告版本")
    if args.request_id and not args.supplement:
        parser.error("--request-id 仅用于 --supplement")
    with httpx.Client(base_url=args.base_url, timeout=15) as client:
        task = get_report(client, args)

    info = task.get("investigation") or {}
    if task["status"] == "FAILED":
        raise SystemExit(info.get("error") or "调查失败，请查看任务日志")
    if task["status"] != "COMPLETED":
        raise SystemExit(f"未知任务状态 {task['status']}")
    if version := task.get("report_version"):
        remaining = (
            f"还可补充 {task['remaining_supplements']} 次" if task["can_supplement"] else "只读"
        )
        print(f"报告 V{version}，{remaining}")
    print(task["result"])
    show_summary(info, can_supplement=task.get("can_supplement", True))
    for source in info.get("sources", []) + info.get("previous_sources", []):
        previous = f"[历史 V{source['version']}] " if source.get("version") else ""
        stage = f"[{source['stage']}] " if source.get("stage") else ""
        position = f"{source['path']}:{source['start_line']}-{source['end_line']}"
        print(f"{previous}{stage}{position}", source.get("url", ""))


if __name__ == "__main__":
    try:
        main()
    except httpx.HTTPStatusError as exc:
        # 参数校验错误可能包含用户原始输入，避免回显材料。
        status = exc.response.status_code
        hint = {
            404: "请核对任务、仓库和版本",
            409: "请核对最新报告版本和请求 ID",
            422: "请核对输入格式和长度",
            503: "入队失败，请查询任务状态",
        }
        raise SystemExit(f"HTTP {status} {hint.get(status, '请求失败')}") from exc
    except httpx.RequestError as exc:
        raise SystemExit(f"API 请求失败，{exc}") from exc
