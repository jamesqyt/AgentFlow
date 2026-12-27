# 只读仓库 MCP 服务 · 源码与项目文档

在项目根目录执行 `docker compose up -d --build`。API 建表后，一次性容器 mcp-init 初始化本地 PostgreSQL 专用角色 agentflow_mcp_reader 和凭证卷。mcp-init 正常退出的状态为 Exited (0)。服务使用项目默认的 db:5432/agent_db。如果改用外部数据库，请先调整读者连接和角色初始化方式。

## 验证一次真实调用

使用 Swagger 导入原版仓库并确认 READY。将示例中的 UUID 换成本机登记的仓库 ID。提交 SHA 是历史版本的完整 40 位标识。

```powershell
docker compose exec worker python -m scripts.demo_mcp_client b22a567c-50fe-43f4-a34d-4465e38ae969 4842c3478033543b68873f68f5e5205f50eba755
```

脚本运行在 Worker 容器内，使用官方 SDK 发现六个工具。默认演示五个源码工具，不会提交 Celery 任务或调用大模型。预期能定位 search_general 的第 47 行及 run_workflow 的两处调用。

## 查询文档并回查原文

首次升级请执行 `docker compose up -d --build`，让 mcp-init 为读者账号补充 document_indexes 和 document_chunks 的 SELECT 权限，并重新创建带有检索配置的服务。仓库卷继续只读挂载。MCP 和 Worker 使用相同的向量模型、Qdrant 地址及检索阈值，MCP 只发起向量查询。当前 Compose 内网中的 Qdrant 没有按账号区分读写权限。

按[文档索引说明](../rag/README.md)确认指定提交有生效索引。以下示例请替换为实际的仓库 ID 和完整 SHA。检索可能将问题及候选文档发送至配置的外部 Embedding 和 Rerank 服务。

```powershell
docker compose exec worker python -m scripts.demo_mcp_client <仓库UUID> <完整SHA> --query "任务暂停之后如何进行人工审批？"
docker compose exec worker python -m scripts.demo_mcp_client <仓库UUID> <完整SHA> --query "如何配置支付宝支付回调？"
```

第一条演示会打印压缩正文、命中顺序、章节及原文链接，并调用 read_file 回查首条证据的实际选中区间。第二条在上游示例文档中应返回 empty。未登记版本返回 NOT_FOUND，已登记但没有生效索引返回 INDEX_NOT_READY。索引由 Worker 构建，查询不会触发重建。

ToolManager 使用 `await manager.execute("search_docs", {"query": "如何审批？"})`。仅开放 query，默认 auto、最多 3 条、1200 Token。完整 ToolExecutionResult 保留原始片段和检索信息。构造模型上下文时只取 `data.context` 并提示降级或截断情况，用 `matches[].selected_ranges` 回查该次检索的引用。partial 即使没有片段也不能当作无匹配。文档说明和源码执行行为需分别核实。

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

不指定 MCP_TEST_REPO 时跳过真实仓库协议测试。额外传入 `-e MCP_TEST_DOCS_SHA=<已建索引的上游完整SHA>` 可启用在线文档测试，按上游 README 第 74 至 76 行验证审批示例。测试只读取已登记快照，不创建仓库或索引。
