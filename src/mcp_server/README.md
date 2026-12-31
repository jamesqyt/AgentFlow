# 只读仓库 MCP 服务 · 源码、项目文档与公开搜索

在项目根目录执行 `docker compose up -d --build`。API 建表后，一次性容器 mcp-init 初始化本地 PostgreSQL 专用角色 agentflow_mcp_reader 和凭证卷。mcp-init 正常退出的状态为 Exited (0)。服务使用项目默认的 db:5432/agent_db。如果改用外部数据库，请先调整读者连接和角色初始化方式。

## 直接提问或检查工具

以下示例用到的 `search_general` 和人工审批流程来自 AgentFlow 的[历史提交 `4842c34`](https://github.com/jamesqyt/AgentFlow/tree/4842c3478033543b68873f68f5e5205f50eba755)。如果只导入了首页案例的 `784ec85`，还需导入这个历史快照，无需切换本地分支。

在 [Swagger UI](http://127.0.0.1:8000/docs) 中调用 `POST /api/v1/repositories`，提交以下请求体。

```json
{"url": "https://github.com/jamesqyt/AgentFlow", "revision": "4842c34"}
```

复制响应中的 `id`，用它查询 `GET /api/v1/repositories/{repository_id}`。确认 `status` 为 `READY` 且 `commit_sha` 以 `4842c34` 开头后，在项目根目录打开 PowerShell，按提示粘贴该 ID。后续命令沿用同一个窗口。

```powershell
$repoId = Read-Host "请输入仓库 ID"
$sha = "4842c3478033543b68873f68f5e5205f50eba755"
docker compose exec worker python -m demo.demo_mcp_client $repoId $sha --ask "普通调用 search_general 会联网搜索网页吗？"
```

`--ask` 在 Worker 容器里直接调用与任务接口相同的 [run_workflow](../agents/workflow.py)，会将问题和查询片段发给配置的模型。脚本直接打印调查步骤和回答，不入队、不创建数据库任务。要获得可轮询的任务 ID，请使用 [HTTP 示例客户端](../../demo/demo_client.py)。

省略 `--ask` 可单独检查 MCP 连接和五个源码工具，无需调用大模型。该历史版本中，预期能定位 `search_general` 的第 47 行及 `run_workflow` 的两处调用。

```powershell
docker compose exec worker python -m demo.demo_mcp_client $repoId $sha
```

## 查询文档并回查原文

首次升级请执行 `docker compose up -d --build`，让 mcp-init 为读者账号补充 document_indexes 和 document_chunks 的 SELECT 权限，并重新创建带有检索配置的服务。仓库卷继续只读挂载。MCP 和 Worker 使用相同的向量模型、Qdrant 地址及检索阈值，MCP 只发起向量查询。当前 Compose 内网中的 Qdrant 没有按账号区分读写权限。

按[文档索引说明](../rag/README.md)确认指定提交有生效索引。以下问题针对原版快照的审批文档。检索可能将问题及候选文档发送至配置的外部 Embedding 和 Rerank 服务。

```powershell
docker compose exec worker python -m demo.demo_mcp_client $repoId $sha --query "任务暂停之后如何进行人工审批？"
docker compose exec worker python -m demo.demo_mcp_client $repoId $sha --query "如何配置支付宝支付回调？"
```

第一条演示会打印压缩正文、命中顺序、章节及原文链接，并调用 read_file 回查首条证据的实际选中区间。第二条在上游示例文档中应返回 empty。未登记版本返回 NOT_FOUND，已登记但没有生效索引返回 INDEX_NOT_READY。索引由 Worker 构建，查询不会触发重建。

ToolManager 使用 `await manager.execute("search_docs", {"query": "如何审批？"})`。仅开放 query，默认 auto、最多 3 条、1200 Token。完整 ToolExecutionResult 保留原始片段和检索信息。构造模型上下文时只取 `data.context` 并提示降级或截断情况，用 `matches[].selected_ranges` 回查该次检索的引用。partial 即使没有片段也不能当作无匹配。文档说明和源码执行行为需分别核实。

## 单独调用源码工具

```python
from src.tools.manager import ToolManager
from src.tools.mcp_client import repository_client
from src.tools.schemas import ToolContext


async def investigate(repository_id, commit_sha):
    context = ToolContext(repository_id=repository_id, commit_sha=commit_sha)
    async with repository_client() as session:
        manager = ToolManager(session, context)
        await manager.discover()  # 加载只读工具白名单内的参数定义
        return await manager.execute("find_definition", {"symbol": "search_general"})
```

- 一次调查共用一个 MCP 会话，退出 `async with` 时释放连接。
- ToolExecutionResult 的 status 区分 success、empty、partial、error。partial 时优先检查 truncated、data.skipped 与 data.next_line。error 时根据 error_code 修正请求，临时调用失败最多尝试两次。连接建立和工具发现异常由调用方处理。
- 六个仓库工具由客户端隐藏并注入 repository_id 和 commit_sha。服务端按登记记录核对组合。服务凭证代表本地受信应用，可读取所有已登记的公开仓库，没有按用户隔离。

## 公开网页搜索

同一 MCP 服务注册 `web_search(query, max_results=5)`，只接收公开查询和 1–10 条的结果上限。配置 `TAVILY_API_KEY` 或 `SERPAPI_API_KEY` 后，MCP 服务优先使用 Tavily，未配置、出错或无命中时尝试 SerpAPI。服务端保留提供商及降级摘要，模型收到标题、网址和摘要。

默认调查只向模型开放六个仓库工具。在 `.env` 中设置 `ENABLE_WEB_SEARCH=true` 后，Worker 允许模型自主使用网页搜索。修改配置后运行 `docker compose up -d worker repository-mcp`。开关控制调查工作流的工具列表，已认证的独立 MCP 客户端可以直接调用该工具。查询会发给第三方，请仅使用公开信息。

也可只对一次演示开启联网。先配置搜索密钥并更新 MCP 容器，再使用上面定义的示例快照。

```powershell
docker compose exec -e ENABLE_WEB_SEARCH=true worker python -m demo.demo_mcp_client $repoId $sha --ask "查阅 LangGraph 官方公开文档，再读取仓库源码，解释本项目 MemorySaver 在重启后能否保留检查点。"
```

在独立的 Python 客户端中，使用 `ToolManager(session, context, allow_web=True)` 并调用 `await manager.discover()` 后，可执行 `await manager.execute("web_search", {"query": "Python pathlib", "max_results": 2})`。网页命中标记为 `reference`，不计入仓库证据。未命中返回 `empty`，服务均无法调用时返回 `WEB_SEARCH_FAILED`。

## 其他 MCP 客户端

受信客户端可从同一 Compose 网络使用 Streamable HTTP 连接 `http://repository-mcp:8001/mcp`。在 Authorization 请求头使用 Bearer 凭证，从受保护卷的 /run/agentflow/token 读取，不要打印或写入仓库。直接使用 SDK 调用仓库工具时需显式提供 repository_id 和 commit_sha，网页搜索不传这两个参数。客户端优先读取 structuredContent，也能读取相同内容的 JSON 文本。不要将服务直接暴露到公网。

## Docker 测试

```powershell
docker compose run --rm --no-deps -T -v "${PWD}/tests:/app/tests:ro" -v "${PWD}/experiment:/app/experiment:ro" -e PYTHONPATH=/app:/app/tests -e MCP_TEST_REPO=$repoId worker python -m unittest test_mcp_tools test_repository test_code_tools test_web_search
```

不指定 MCP_TEST_REPO 时跳过真实仓库协议测试。额外传入 `-e MCP_TEST_DOCS_SHA=<已建索引的上游完整SHA>` 可启用在线文档测试，按上游 README 第 74 至 76 行验证审批示例。测试只读取已登记快照，不创建仓库或索引。
