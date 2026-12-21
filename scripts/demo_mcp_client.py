"""在 Worker 内验证工具发现、参数隔离和五种实际调用。"""

import argparse
import asyncio

from src.tools.manager import ToolManager
from src.tools.mcp_client import repository_client
from src.tools.schemas import ToolContext


async def demo(context: ToolContext):
    async with repository_client() as session:
        manager = ToolManager(session, context)
        schemas = await manager.discover()
        print("已发现工具", [tool["function"]["name"] for tool in schemas])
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
    # 启动异步程序
    asyncio.run(demo(ToolContext(**vars(parser.parse_args()))))
