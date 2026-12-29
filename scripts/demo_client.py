"""通过本机 API 提交一次仓库调查，等待回答并打印可回查的来源。"""

import argparse
import time

import httpx


def show_summary(info: dict):
    """HTTP 和直接调查共用输出。旧任务没有调查摘要时只展示原有回答和来源。"""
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
        print("请补充", item)
    if usage := info.get("usage"):
        tokens = usage["total_tokens"]
        print(
            f"模型调用 {usage['model_calls']} 次，工具申请 {usage['tool_requests']} 次，"
            f"实际执行 {usage['tool_executions']} 次，含重试共尝试 {usage['tool_attempts']} 次，"
            f"总 Token {tokens if tokens is not None else '未知'}，耗时 {usage['duration_ms']} ms"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository_id", help="已导入仓库的 UUID")
    parser.add_argument("commit_sha", help="已登记的完整 40 位提交 SHA")
    parser.add_argument("prompt", help="关于该版本的问题")
    parser.add_argument("--base-url", default="http://localhost:8000", help="API 服务地址")
    args = parser.parse_args()
    payload = {
        "prompt": args.prompt,
        "snapshot": {"repository_id": args.repository_id, "commit_sha": args.commit_sha},
    }

    with httpx.Client(base_url=args.base_url, timeout=15) as client:
        created = client.post("/api/v1/tasks", json=payload).raise_for_status().json()
        path = f"/api/v1/tasks/{created['task_id']}"
        print(f"任务 {created['status']}，可随时查询 {client.base_url.join(path)}")

        # 只轮询已创建的任务，退出脚本不会撤销后台调查。
        status = created["status"]
        while True:
            time.sleep(2)
            task = client.get(path).raise_for_status().json()
            if task["status"] != status:
                status = task["status"]
                print(status)
            if status not in ("PENDING", "RUNNING"):
                break

        info = task.get("investigation") or {}
        if status == "FAILED":
            raise SystemExit(info.get("error") or "调查失败，请查看任务日志")
        if status != "COMPLETED":
            raise SystemExit(f"未知任务状态 {status}")
        print(task["result"])
        show_summary(info)
        for source in info.get("sources", []):
            stage = f"[{source['stage']}] " if source.get("stage") else ""
            print(
                f"{stage}{source['path']}:{source['start_line']}-{source['end_line']} {source['url']}"
            )


if __name__ == "__main__":
    try:
        main()
    except httpx.HTTPStatusError as exc:
        raise SystemExit(f"HTTP {exc.response.status_code} {exc.response.text}") from exc
    except httpx.RequestError as exc:
        raise SystemExit(f"API 请求失败，{exc}") from exc
