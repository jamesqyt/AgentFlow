# AgentFlow · 代码仓库智能诊断助手

**在指定的 Git 提交上追踪代码行为，拿到附有文件、行号和原文链接的诊断报告。** 当源码无法解释现场现象时，你可以在同一任务里补充脱敏日志或复现步骤，对比新旧报告，查看哪些判断发生了变化。

例如，旧版系统在 Worker 重启后提示找不到审批检查点。一次调查可以核对检查点存储方式和任务 ID 的传递路径。如果补充记录显示首次执行与恢复使用了不同的 ID，就需要先排查标识传递。报告会保留此前的判断和证据，供你逐条核实。

| 能力 | 实现 |
| --- | --- |
| 调查与复核 | LangGraph 编排两个 LangChain Agent。调查 Agent 自主选工具，独立路由判断是否复核，必要时再定向补查一次 |
| 源码与文档 | 只读 MCP 服务查找文件、Python 定义与候选引用。Markdown 文档通过关键词和 Qdrant 向量检索召回，按需重排并返回原文区间 |
| 异步诊断 | FastAPI 接收请求，Redis 传递任务，Celery Worker 执行调查，PostgreSQL 保存快照、执行记录和最多四版报告 |

**适用范围**　v1.0.0 面向可信本地环境中的公开 GitHub 仓库，提供 Swagger 和命令行客户端。服务只读取目标仓库，不运行其中的代码，也不修改仓库。模型的归因需要结合原文和现场信息核实。

[第一次调查](#第一次调查) · [补充材料](#4-在原任务上补充材料) · [架构图与代码入口](ARCHITECTURE.md) · [开发与验证](#开发与验证)

## 本地启动

准备 Git、Docker 和支持 `!override` 的 Docker Compose。首次构建需要联网下载镜像、Python 依赖和分词词表。首次获取源码可在 PowerShell 中执行以下命令。已有本地项目时直接进入原目录，以便复用 Compose 数据卷。

```powershell
git clone https://github.com/jamesqyt/AgentFlow.git
Set-Location AgentFlow
```

在根目录创建本机配置。已有 `.env` 时保留原文件。

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

- 在 `.env` 中配置 `LLM_BASE_URL`、`LLM_MODEL` 和 `LLM_API_KEY`。使用支持工具调用的 OpenAI 兼容模型。问题和工具读取的片段会发给该模型。
- 可选的[联网搜索](src/mcp_server/README.md#公开网页搜索)默认关闭。设置 `ENABLE_WEB_SEARCH=true` 并配置 `TAVILY_API_KEY` 或 `SERPAPI_API_KEY` 后，模型可自主查询公开资料。搜索词会发给第三方，请勿在启用时提交私有代码、密钥或敏感日志。
- 只查源码时可设 `RAG_AUTO_INDEX=false`。默认开启文档索引，需要按[文档检索说明](src/rag/README.md)配置 `EMBED_*` 和 `RERANK_*`。索引和检索可能把文档片段及查询发给外部服务并产生费用。
- **从旧版升级时**，先在旧服务处理完排队、执行中和待审批的任务。旧审批依赖 Worker 进程内的检查点，升级后无法恢复。已有仓库调查是否支持补充，以任务详情的 `can_supplement` 为准。

```powershell
docker compose config --quiet
docker compose up -d --build --wait
docker compose ps -a
Invoke-RestMethod http://localhost:8000/health
```

健康检查返回 `healthy` 后，打开 [Swagger](http://localhost:8000/docs)。正常情况下有六个常驻服务，一次性服务 `mcp-init` 显示 `Exited (0)` 表示初始化成功。默认加载 [本地覆盖配置](docker-compose.override.yml)，仅向本机发布 8000、5432 和 6379 端口。请勿只加载主配置或将服务直接暴露到公网。使用 `docker compose stop` 停止服务，`docker compose start` 重新启动。删除数据卷会丢失报告、仓库和索引。

## 第一次调查

### 1. 导入一个可复现的版本

示例调查的是本仓库的历史提交 [4842c34](https://github.com/jamesqyt/AgentFlow/commit/4842c3478033543b68873f68f5e5205f50eba755)，其中包含旧版写作和审批流程。在 PowerShell 中执行以下命令。也可以在 Swagger 使用 `POST /api/v1/repositories` 和 `GET /api/v1/repositories/{id}`。

```powershell
$api = "http://localhost:8000/api/v1"
$body = @{
    url = "https://github.com/jamesqyt/AgentFlow"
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

在 `investigation.collaboration` 中，`route` 说明为何直接返回或进入复核，`review` 记录复核意见，`follow_up` 表示是否补查。即使初查阶段出现 `BUDGET_EXHAUSTED`，后续复核仍可能解决问题。各阶段用量见 `collaboration.stages`，本轮用量见 `investigation.usage`。详见[多智能体协作](ARCHITECTURE.md#多智能体协作)。

### 4. 在原任务上补充材料

以第 1 步导入的仓库为例，先调查旧版人工审批为何无法恢复。拿到 V1 报告后，再提供一条模拟现场记录。`report_version` 表示诊断报告版本，仓库提交始终不变。

```powershell
docker compose exec worker python -m scripts.demo_client $repo.id $repo.commit_sha "人工审批后恢复工作流找不到检查点，可能是什么原因？" --base-url http://api:8000
$task = Read-Host "粘贴上面查询地址末尾的任务 ID"
$request = [guid]::NewGuid()
"initial_task_id=A resume_task_id=B worker_before=P1 worker_after=P2 error=checkpoint_missing" | docker compose exec -T worker python -m scripts.demo_client --task-id $task --version 1 --supplement - --request-id $request --base-url http://api:8000
```

客户端等待 V2 发布，打印新结论、材料摘要、判断变化及来源。对比两份报告时，可以留意任务 ID 不一致会如何影响排查顺序。用下面两条命令分别查看 V1 和最新进度。

```powershell
docker compose exec worker python -m scripts.demo_client --task-id $task --version 1 --base-url http://api:8000
docker compose exec worker python -m scripts.demo_client --task-id $task --base-url http://api:8000
```

Docker、本机和 Swagger 三种提交方式任选一种。本机可用 `python scripts/demo_client.py --task-id $task --version 1 --supplement ./detail.txt` 从 UTF-8 文件读取材料。每次最多 8000 字符。**请先移除凭证、个人信息和其他敏感内容。** 服务端只做基础脱敏，材料仍会发送给配置的对话模型。补充调查禁用联网搜索和文档向量检索。服务仅用于可信环境。

在 Swagger 中使用 `POST /api/v1/tasks/{task_id}/supplements`，提交以下 JSON。`expected_version` 填最新已读报告版本，`request_id` 每次新补充生成一个 UUID。

```json
{
  "expected_version": 1,
  "request_id": "40ae8f12-050e-49c1-9137-97b51ebfa79b",
  "content": "initial_task_id=A resume_task_id=B worker_before=P1 worker_after=P2"
}
```

- 提交前用 `GET /api/v1/tasks/{task_id}` 查看 `can_supplement` 和 `remaining_supplements`。V1 最多再成功补充三次。指定 `?version=1` 可随时只读查看已发布的 V1。
- HTTP 202 返回这次请求的状态和 `target_version`。网络中断时，沿用相同的任务、请求 ID、版本和内容重试即可，不会重复执行。遇到 HTTP 409 时先查询最新进度，检查是否已有其他请求、版本过期或请求 ID 冲突。
- 查询最新进度时，核对 `last_supplement.request_id` 和 `last_supplement.status`。若补充失败，原报告仍为 `COMPLETED`，失败原因见 `last_supplement.error`。解决问题后，用新的请求 ID 重新提交。
- Worker 领取调查时若暂时连不上数据库，任务保持 `PENDING`，Celery 会自动重试，间隔最长 60 秒。数据库恢复后无需重新提交。若一直处于排队状态，请检查 Worker、Redis 和数据库连接。
- Worker 执行期间若异常退出，API 会在心跳中断约 5 分钟后结束这一轮。首次调查失败可重新创建任务，续查失败时可沿用原版本再次补充。正常运行的慢任务不会因为执行时间长而被回收。
- V4 发布后任务只读。若仍显示 `NEEDS_USER_INPUT`，表示部分结论还缺现场依据，客户端会列出“建议进一步核实”的事项，当前任务不再接受新材料。
- 新报告的 `investigation.diagnosis_update` 给出材料摘要和判断变化。`sources` 只列本轮已读原文，`previous_sources` 按版本标明历史位置，`cumulative_usage` 汇总已发布报告的用量。详见[补充材料与报告版本](ARCHITECTURE.md#补充材料与报告版本)。

## 开发与验证

- [架构和代码入口](ARCHITECTURE.md) · [仓库导入与同步](src/api/routes/repositories.py) · [源码查询接口](src/api/routes/code.py)
- [MCP 工具测试与直接提问](src/mcp_server/README.md) · [文档索引与检索](src/rag/README.md)
- [固定版本问答评测](evals/repository/README.md) · [原版任务回放](scripts/baseline.py)

使用 Python 3.13 和 uv 在项目根目录运行以下检查。默认测试无需真实模型密钥，首次运行需要下载依赖和分词词表。依赖独立数据库、Qdrant 和已导入仓库的集成用例会显示跳过原因。

```powershell
uv run --locked --extra dev ruff check src scripts tests
uv run --locked --extra dev python -m pytest -q -rs
```

**验收一条完整诊断**　按上文第 1、4 步运行。检查 V1 来源链接中的提交 SHA，补充后确认任务 ID 和 SHA 保持不变、版本变为 V2、V1 仍可查询。用相同请求 ID 和内容重试，应返回同一目标版本。以上检查验证服务和报告流程，跨题集的模型效果对比另行开展。

如需回放旧版审批流程，请在已有完整 Git 历史且已启动本项目 Worker 的目录中执行 `python scripts/baseline.py`。它复用当前 Worker 镜像，在断网容器内用预设模型响应运行原版代码，结果写入 `docs/baseline/step01.json`。

## 许可

本项目基于 Akhilesh Malthi 的 [Multi-Agent System using LangGraph](https://github.com/AkhileshMalthi/multi-agent-system-using-langgraph) 开发，采用 [MIT 许可](LICENSE)。
