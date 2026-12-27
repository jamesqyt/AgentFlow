"""在 Worker 内演示源码查询，指定 --query 时检索文档并回查第一条证据。"""

import argparse
import asyncio

from src.tools.manager import ToolManager
from src.tools.mcp_client import repository_client
from src.tools.schemas import ToolContext


async def show_docs(manager: ToolManager, query: str):
    result = await manager.execute("search_docs", {"query": query})
    print("search_docs", result.status, result.latency_ms, "ms")
    if result.status == "error":
        raise RuntimeError(f"{result.error_code} {result.error_message}")
    if result.status == "empty":
        print("当前版本的文档中未检索到相关说明")
        return

    data = result.data
    if result.status == "partial":
        print("检索不完整", data["skipped"], "截断", result.truncated)
    print(data["context"])
    for rank, hit in enumerate(data["matches"], 1):
        print(rank, hit["label"], hit["path"], " / ".join(hit["heading_path"]))
        for location in hit["selected_ranges"]:
            print(location["url"])

    # 压缩后的证据可能由多个不连续区间组成，逐段读取同一提交的原文。
    if data["matches"]:
        for location in data["matches"][0]["selected_ranges"]:
            args = {key: location[key] for key in ("path", "start_line", "end_line")}
            original = await manager.execute("read_file", args)
            if original.status == "error":
                raise RuntimeError(f"{original.error_code} {original.error_message}")
            print("read_file", original.status, original.data["url"])
            print(original.data["content"])


async def demo(context: ToolContext, query: str | None = None):
    async with repository_client() as session:
        manager = ToolManager(session, context)
        schemas = await manager.discover()
        print("已发现工具", [tool["function"]["name"] for tool in schemas])
        if query is not None:
            await show_docs(manager, query)
            return
        examples = {
            "list_files": {"directory": "src/agents"},
            "search_code": {"query": "MemorySaver", "file_pattern": "src/*.py"},
            "find_definition": {"symbol": "search_general"},
            "read_file": {"path": "src/agents/tools.py", "start_line": 81, "end_line": 81},
            "find_references": {"symbol": "run_workflow"},
        }
        for name, args in examples.items():
            result = await manager.execute(name, args)
            print(name, result.status, result.latency_ms, "ms")
            if result.error_code:
                raise RuntimeError(result.error_code)
            data = result.data
            if "matches" in data:
                for hit in data["matches"]:
                    print(hit["kind"], hit["path"], hit["start_line"])
            else:
                print(data.get("content", data.get("files")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()      # 获取命令行参数
    parser.add_argument("repository_id")
    parser.add_argument("commit_sha")
    parser.add_argument("--query", help="查询文档并回查原文，可能调用外部向量和重排服务")
    args = parser.parse_args()
    context = ToolContext(repository_id=args.repository_id, commit_sha=args.commit_sha)
    asyncio.run(demo(context, args.query))
