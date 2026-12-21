# Step 03-C · 只读仓库 MCP 服务

在项目根目录执行 `docker compose up -d --build`。API 建表后，一次性容器 mcp-init 初始化本地 PostgreSQL 专用角色 agentflow_mcp_reader 和凭证卷。mcp-init 正常退出的状态为 Exited (0)。服务使用项目默认的 db:5432/agent_db。如果改用外部数据库，请先调整读者连接和角色初始化方式。

## 验证一次真实调用

使用 Swagger 导入原版仓库并确认 READY。将示例中的 UUID 换成本机登记的仓库 ID。提交 SHA 是历史版本的完整 40 位标识。

```powershell
docker compose exec worker python -m scripts.demo_mcp_client b22a567c-50fe-43f4-a34d-4465e38ae969 4842c3478033543b68873f68f5e5205f50eba755
```

脚本运行在 Worker 容器内，使用官方 SDK 发现和调用五个工具，不会提交 Celery 任务或调用大模型。预期能定位 search_general 的第 47 行及 run_workflow 的两处调用。

## 在调查中使用

```python
from src.tools.manager import ToolManager
from src.tools.mcp_client import repository_client
from src.tools.schemas import ToolContext


async def investigate(repository_id, commit_sha):
    context = ToolContext(repository_id=repository_id, commit_sha=commit_sha)
    async with repository_client() as session:
        manager = ToolManager(session, context)
        schemas = await manager.discover()  # 可传给 llm.bind_tools(schemas)
        return await manager.execute("find_definition", {"symbol": "search_general"})
```

- 调查暂停时退出 async with，恢复时根据仓库 ID 和 SHA 重建连接。不要把连接对象存入图状态。
- ToolExecutionResult 的 status 区分 success、empty、partial、error。partial 时优先检查 truncated、data.skipped 与 data.next_line。error 时根据 error_code 修正请求，临时调用失败最多尝试两次。连接建立和工具发现异常由调用方处理。
- web_search 仅在显式启用 allow_web=True 后作为本地工具出现。它会把查询发往外部服务，限公开信息使用。
- 客户端隐藏并注入 repository_id 和 commit_sha。服务端按登记记录核对组合。服务凭证代表本地受信应用，可读取所有已登记的公开仓库，没有按用户隔离。

## 其他 MCP 客户端

受信客户端可从同一 Compose 网络使用 Streamable HTTP 连接 `http://repository-mcp:8001/mcp`。在 Authorization 请求头使用 Bearer 凭证，从受保护卷的 /run/agentflow/token 读取，不要打印或写入仓库。直接使用 SDK 时需在工具参数中显式提供 repository_id 和 commit_sha。客户端优先读取 structuredContent，也能读取相同内容的 JSON 文本。不要将服务直接暴露到公网。

## Docker 测试

```powershell
docker compose run --rm --no-deps -T -v "${PWD}/tests:/app/tests:ro" -e PYTHONPATH=/app:/app/tests -e MCP_TEST_REPO=b22a567c-50fe-43f4-a34d-4465e38ae969 worker python -m unittest test_mcp_tools test_repository test_code_tools test_web_search
```

不指定 MCP_TEST_REPO 时跳过真实仓库协议测试。脚本使用已有的只读快照，不创建测试仓库记录。
