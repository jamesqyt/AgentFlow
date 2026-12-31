<h1 align="center">
  <img src="assets/agentflow.svg" alt="AgentFlow · 多智能体代码仓库诊断助手" width="100%">
</h1>

<p align="center">
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/version-v1.0.0-007ec6" alt="项目版本 v1.0.0"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.13%2B-3776AB" alt="Python 3.13+"></a>
  <a href="ARCHITECTURE.md#谁决定是否复核"><img src="https://img.shields.io/badge/LangGraph-1.0.7%2B-07877A" alt="LangGraph 1.0.7+"></a>
  <a href="src/mcp_server/README.md"><img src="https://img.shields.io/badge/MCP-Streamable%20HTTP-7652C8" alt="MCP Streamable HTTP"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-4c1" alt="MIT License"></a>
</p>

<p align="center">
  <a href="#快速开始"><strong>快速开始</strong></a> &nbsp;·&nbsp;
  <a href="ARCHITECTURE.md">系统架构</a> &nbsp;·&nbsp;
  <a href="src/mcp_server/README.md">MCP 工具</a> &nbsp;·&nbsp;
  <a href="src/rag/README.md">文档检索</a>
</p>

**AgentFlow** 在公开 GitHub 仓库的指定提交上排查问题。调查 Agent 通过 MCP 读取源码和文档，复核 Agent 按需独立查证。你可以点击报告里的源码链接核对原文，也可以补充脱敏日志继续调查。

## 一次真实调查

> **提交了补充材料，任务显示 `COMPLETED`，报告却还是 V1。续查成功了吗？**

**还不能确定。** AgentFlow 查了自己的[失败回退逻辑](https://github.com/jamesqyt/AgentFlow/blob/784ec853c72cc3ce72eb7ac0a3429ef094e5bbf1/src/database/crud.py#L110-L133)，发现续查失败时，系统也会保留 V1 并把主任务标为 `COMPLETED`。要确认[新版已发布](https://github.com/jamesqyt/AgentFlow/blob/784ec853c72cc3ce72eb7ac0a3429ef094e5bbf1/src/worker/celery_app.py#L173-L199)，还得核对本次补充请求的状态和报告版本号。

<details>
<summary>查看两轮调查记录，了解复核 Agent 修正了什么</summary>

**第一轮**，初查只覆盖了[客户端的轮询逻辑](https://github.com/jamesqyt/AgentFlow/blob/784ec853c72cc3ce72eb7ac0a3429ef094e5bbf1/demo/demo_client.py#L88-L108)。复核 Agent 读取[服务端查询接口](https://github.com/jamesqyt/AgentFlow/blob/784ec853c72cc3ce72eb7ac0a3429ef094e5bbf1/src/api/routes/tasks.py#L120-L170)和失败回退逻辑后，要求补查 Worker。补查确认，成功发布时报告版本会加一。

**第二轮**，我们补充了模拟现场记录。查询没有指定版本，最近一次补充的请求 ID 与回执一致，状态为 `FAILED`，错误为 Worker 心跳超时。复核 Agent 撤回了初稿中“继续查询 V2”的建议，因为这次续查没有发布 V2。仅凭心跳超时也无法断定进程已经退出。

下表记录 AgentFlow 实际生成的两版诊断报告。两轮均使用 `deepseek-v4.1-flash-1214` 和真实 MCP 服务，关闭网页搜索。

| 诊断报告 | 协作路径 | 停止原因 | 模型调用 | 工具执行 |
| --- | --- | --- | ---: | ---: |
| V1 | `REVIEW → FOLLOW_UP` | `NEEDS_USER_INPUT` | 12 | 8 |
| V2 | `REVIEW → REVISE` | `ANSWER_READY` | 7 | 4 |

</details>

## 快速开始

准备 Git、Docker Compose v2 和支持工具调用的 OpenAI 兼容模型。在同一个 **PowerShell 7** 窗口中执行以下命令。

### 1. 配置模型

```powershell
git clone --branch multiAgent https://github.com/jamesqyt/AgentFlow.git
Set-Location AgentFlow
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

编辑 `.env`，填写 `LLM_BASE_URL`、`LLM_MODEL` 和 `LLM_API_KEY`。先体验源码调查，设置 `RAG_AUTO_INDEX=false`，保留 `ENABLE_WEB_SEARCH=false`。

> 模型服务会收到问题、读取的片段和补充材料，调用可能产生费用。请先脱敏，勿提交 `.env`。

### 2. 启动服务并导入仓库

示例使用[案例中的提交](https://github.com/jamesqyt/AgentFlow/tree/784ec853c72cc3ce72eb7ac0a3429ef094e5bbf1)。要调查其他仓库，替换 `url` 并删除 `revision` 即可使用默认分支。

```powershell
docker compose up -d --build --wait

$ErrorActionPreference = "Stop"
$api = "http://localhost:8000/api/v1"
$body = @{ url = "https://github.com/jamesqyt/AgentFlow" revision = "784ec85" } 
| ConvertTo-Json
$repo = Invoke-RestMethod -Method Post "$api/repositories" -ContentType application/json -Body $body
while ($repo.status -eq "IMPORTING") {
    Start-Sleep -Seconds 2
    $repo = Invoke-RestMethod "$api/repositories/$($repo.id)"
}
if ($repo.status -ne "READY") { throw $repo.error }
```

### 3. 提问并查看报告

```powershell
$question = "补充材料后任务显示 COMPLETED，报告仍是 V1。续查成功了吗？请核对接口和写回逻辑。"
docker compose exec -T worker python -u -m demo.demo_client `
    $repo.id $repo.commit_sha $question --base-url http://api:8000
```

[演示客户端](demo/demo_client.py)会打印查询地址，自动轮询并展示报告。记下地址末尾的任务 ID，方便在[本地 API 文档](http://127.0.0.1:8000/docs)中查询。若看到 `NEEDS_USER_INPUT`，可按提示补充材料。

<details>
<summary><strong>继续调查并回看 V1</strong></summary>

以下示例基于刚生成的 V1。每个任务最多成功补充三次，始终使用同一份源码快照。

```powershell
$taskId = Read-Host "粘贴任务 ID"
$note = "模拟现场记录。未指定版本，报告仍为 V1。补充请求 ID 与回执一致，状态为 FAILED，错误为 Worker 心跳超时。"
$note | docker compose exec -T worker python -u -m demo.demo_client `
    --base-url http://api:8000 --task-id $taskId --version 1 --supplement -

(Invoke-RestMethod "$api/tasks/${taskId}?version=1").result
```

网络中断时，用相同材料、版本和客户端打印的 `--request-id` 重试。[查看版本发布和失败回退规则](ARCHITECTURE.md#如何确认本轮是否成功)。

</details>

<details>
<summary><strong>启用文档检索或网页搜索</strong></summary>

- [文档检索](src/rag/README.md#配置)需要配置 1024 维 Embedding 和重排服务。设置 `RAG_AUTO_INDEX=true` 后，新导入的 Markdown 会自动建索引。已有快照可[手动构建](src/rag/README.md#构建和检查)。
- [公开网页搜索](src/mcp_server/README.md#公开网页搜索)需要 `ENABLE_WEB_SEARCH=true` 和 Tavily 或 SerpAPI 密钥。网页结果仅作参考。

修改 `.env` 后执行 `docker compose up -d`。启用这些服务后，文档片段、候选内容或查询词可能发送给相应的第三方。

</details>

<details>
<summary><strong>检查服务与排查问题</strong></summary>

运行 `docker compose ps -a` 查看状态。`mcp-init` 完成凭证初始化后会正常退出，`Exited (0)` 表示成功。任务一直等待时，运行 `docker compose logs --tail 80 worker redis repository-mcp`。使用 `docker compose down` 停止服务并保留数据卷。

</details>

## 开发与实验

- [LangGraph 协作流程](ARCHITECTURE.md#谁决定是否复核) · [工具结果如何成为证据](ARCHITECTURE.md#哪些结果能进入报告) · [源码导航](ARCHITECTURE.md#开发导航)
- [多智能体调查记录](experiment/repository/results/step10-12.md) · [文档检索实验](experiment/retrieval/REPORT.md)
