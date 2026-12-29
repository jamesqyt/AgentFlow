# AgentFlow · 只读代码仓库调查助手

导入公开 GitHub 仓库，选定一次提交，然后提问。调查 Agent 追踪调用、阅读源码和检索文档。初查后，模型独立判断是否交给复核 Agent 验证。若仍缺关键依据，调查 Agent 可以定向补查一轮。你可以打开回答附带的 GitHub 链接，在同一版本核对原文。

例如，原版项目的 `search_general` 名称像一个网页搜索工具。要确认普通调用做了什么，可以顺着它对 `llm_research` 的调用读到模型请求。

## 本地启动

准备 Docker 和 Docker Compose。在项目根目录执行以下 PowerShell 命令。已有 `.env` 时保留本机配置。

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

- 在 `.env` 中配置 `LLM_BASE_URL`、`LLM_MODEL` 和 `LLM_API_KEY`。使用支持工具调用的 OpenAI 兼容模型。问题和工具读取的片段会发给该模型。
- 可选的[联网搜索](src/mcp_server/README.md#公开网页搜索)默认关闭。设置 `ENABLE_WEB_SEARCH=true` 并配置 `TAVILY_API_KEY` 或 `SERPAPI_API_KEY` 后，模型可自主查询公开资料。搜索词会发给第三方，请勿在启用时提交私有代码、密钥或敏感日志。
- 只查源码时可设 `RAG_AUTO_INDEX=false`。默认开启文档索引，需要按[文档检索说明](src/rag/README.md)配置 `EMBED_*` 和 `RERANK_*`。索引和检索可能把文档片段及查询发给外部服务并产生费用。
- **从旧版升级时**，先在旧服务处理完排队、执行中和待审批的任务。旧审批依赖 Worker 进程内的检查点。升级后历史任务只读，无法恢复旧审批。

```powershell
docker compose up -d --build
docker compose ps -a
```

打开 [Swagger](http://localhost:8000/docs)。一次性服务 `mcp-init` 显示 `Exited (0)` 表示初始化成功。

## 第一次调查

### 1. 导入一个可复现的版本

在 PowerShell 中执行以下命令。也可以在 Swagger 使用 `POST /api/v1/repositories` 和 `GET /api/v1/repositories/{id}`。

```powershell
$api = "http://localhost:8000/api/v1"
$body = @{
    url = "https://github.com/jamesqyt/multi-agent-system-using-langgraph"
    revision = "4842c34"
} | ConvertTo-Json
$repo = Invoke-RestMethod -Method Post -Uri "$api/repositories" -ContentType "application/json" -Body $body
do {
    Start-Sleep -Seconds 2
    $repo = Invoke-RestMethod "$api/repositories/$($repo.id)"
} while ($repo.status -eq "IMPORTING")
if ($repo.status -ne "READY") { throw $repo.error }
$repo | Select-Object id, commit_sha, status
```

`READY` 表示源码可读。要查文档，可在 Swagger 查询 `GET /api/v1/repositories/{repository_id}/revisions/{commit_sha}/index`，确认 `active_index_id` 有值。关闭自动索引后，可对同一路径发送 `POST` 手动构建。

### 2. 提问并等待结果

在同一个 PowerShell 窗口运行示例客户端。它在 Worker 容器里通过 HTTP 访问 API，提交一次任务，随后轮询并打印回答和来源。

```powershell
docker compose exec worker python -m scripts.demo_client $repo.id $repo.commit_sha "普通调用 search_general 会联网搜索网页吗？" --base-url http://api:8000
```

如果本机已安装 Python 和 `httpx`，可直接执行 `python scripts/demo_client.py $repo.id $repo.commit_sha "普通调用 search_general 会联网搜索网页吗？"`。默认访问 `http://localhost:8000`。

### 3. 在 Swagger 核对请求与结果

向 `POST /api/v1/tasks` 提交以下 JSON。请将示例 UUID 换成第 1 步的 `id`，并使用该仓库已登记的完整 40 位 SHA。新任务必须包含 `prompt` 和 `snapshot`。

```json
{
  "prompt": "普通调用 search_general 会联网搜索网页吗？",
  "snapshot": {
    "repository_id": "b22a567c-50fe-43f4-a34d-4465e38ae969",
    "commit_sha": "4842c3478033543b68873f68f5e5205f50eba755"
  }
}
```

HTTP 202 响应包含 `task_id` 和 `status`。用 `GET /api/v1/tasks/{task_id}` 查询进度。已通过客户端提交时，复制查询地址末尾的任务 ID 即可，无需再次提交。

| 状态 | 如何查看 |
| --- | --- |
| `PENDING` / `RUNNING` | 任务已排队或正在执行，稍后再次查询 |
| `COMPLETED` | `result` 是文本回答，`investigation.snapshot` 是所查版本，`investigation.sources` 提供路径、行号和链接 |
| `FAILED` | 查看 `investigation.error`，必要时检查 Worker 日志 |

任务自动结束，无需审批。`agent_logs` 记录工具执行摘要。若提交时收到 HTTP 404，请核对仓库 ID 和 SHA 是否对应同一份已登记的快照。服务日志可用 `docker compose logs --tail 100 worker repository-mcp` 查看。

查看 `investigation.stop_reason` 判断结论是否完整。`NEEDS_USER_INPUT` 表示调查已结束，仍需提供 `required_inputs` 列出的脱敏材料。`open_questions` 列出待确认事项。

在 `investigation.collaboration` 中，`route` 说明为何直接返回或进入复核，`review` 记录复核意见，`follow_up` 表示是否补查。即使初查阶段出现 `BUDGET_EXHAUSTED`，后续复核仍可能解决问题。各阶段用量见 `collaboration.stages`，总用量见 `investigation.usage`。详见[多智能体协作](ARCHITECTURE.md#多智能体协作)。

## 开发与验证

- [架构和代码入口](ARCHITECTURE.md) · [仓库导入与同步](src/api/routes/repositories.py) · [源码查询接口](src/api/routes/code.py)
- [MCP 工具测试与直接提问](src/mcp_server/README.md) · [文档索引与检索](src/rag/README.md)
- [固定版本问答评测](evals/repository/README.md) · [原版任务回放](scripts/baseline.py)

要回放旧版审批流程，请在本机已有 `multi-agent-system-using-langgraph-worker:latest` 镜像和完整 Git 历史时执行 `python scripts/baseline.py`。它在断网容器内用预设模型响应运行原版代码，结果写入 `docs/baseline/step01.json`。

## 许可

本项目基于 Akhilesh Malthi 的 [Multi-Agent System using LangGraph](https://github.com/AkhileshMalthi/multi-agent-system-using-langgraph) 开发，采用 [MIT 许可](LICENSE)。
