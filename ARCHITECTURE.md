# AgentFlow 架构

AgentFlow 的目标是让调查 Agent 与复核 Agent 协作完成仓库调查。Step 06 已实现单 Agent 多轮调查和 [A 组评测](evals/repository/README.md)，后续在同一条工作流中加入[多智能体协作](#多智能体协作规划)。

## 当前实现

一次调查固定一个公开 GitHub 仓库和一次提交。用户提交问题，FastAPI 保存任务，Celery Worker 在后台运行单个 Agent。模型决定下一步查什么，应用负责限定仓库、版本和可用工具。

```mermaid
flowchart LR
    User[Swagger 或示例客户端] -->|提交与查询| API[FastAPI]
    API -->|任务及快照| DB[(PostgreSQL)]
    API -->|任务 ID| Broker[(Redis)]
    Broker --> Worker[Celery Worker]
    Worker -->|保存调查结果| DB
    Worker -->|run_workflow| Agent[LangChain create_agent]
    Agent <-->|问题与工具反馈| Model[对话模型]
    Agent <-->|ToolManager| MCP[只读 MCP 服务]
    MCP --> Git[(Git 仓库卷)]
    MCP --> DB
    MCP --> Vector[(Qdrant)]
```

## 从请求到回答

1. [任务路由](src/api/routes/tasks.py)接收 `prompt` 和 `snapshot`。[数据库操作](src/database/crud.py)确认 `repository_id + commit_sha` 已登记，写入 `PENDING` 并提交事务。消息投递成功后，API 返回 HTTP 202 和任务 ID。
2. [Celery Worker](src/worker/celery_app.py) 领取 `execute_workflow(task_id)`，从数据库读取问题和快照，将任务标为 `RUNNING`。Worker 等待 [run_workflow](src/agents/workflow.py) 执行结束，提交请求的客户端可随时查询状态。
3. 工作流在一次 MCP 会话内发现工具，用 LangChain 的 `create_agent` 构建 LangGraph 调查循环。[调查逻辑](src/agents/research_agent.py)把模型发出的工具调用交给 [ToolManager](src/tools/manager.py)，再把工具反馈发给模型。每轮只执行一次工具调用，最多六次，额度耗尽后保留一次回答机会。
4. Worker 将回答、快照、来源和执行日志保存到 PostgreSQL。客户端用 `GET /api/v1/tasks/{task_id}` 获取 `result`、`investigation` 和 `agent_logs`。成功时状态为 `COMPLETED`，失败时为 `FAILED`，原因见 `investigation.error`。

[命令行直接提问](src/mcp_server/README.md)使用相同的 `run_workflow`，跳过任务入队和持久化，适合观察工具调用。验证完整 HTTP 链路时使用 [demo_client.py](scripts/demo_client.py)。

## Step 06 多轮调查

模型从用户问题和已有消息中判断还缺什么，选择一次工具调用或直接回答。程序每轮更新剩余额度，提示模型区分候选位置与原文。规划沿用本轮模型请求，没有单独的规划模型。

- 同一次调查内，程序按工具名称和补齐默认值后的参数识别重复请求。首次重复会向模型返回 `DUPLICATE_ACTION`，再次连续重复则关闭工具。修改关键词、翻页、补读不同行号和修正参数仍然允许。
- 每轮只执行第一个请求，最多放行 6 次，模型最多调用 7 次。触及边界时，最后一次模型请求只包含问题和已读材料，避免模型沿用工具调用协议。图中的执行历史仍然完整。只有候选位置时最多展示 5 个位置，不能据此确认实现。
- `investigation.stop_reason` 记录调查为什么结束。正常原因包括 `ANSWER_READY`、`INSUFFICIENT_EVIDENCE`、`NEEDS_USER_INPUT`。重复操作、预算用尽、权限拒绝及快照不一致分别记为 `REPEATED_ACTION`、`BUDGET_EXHAUSTED`、`ACCESS_DENIED`、`SCOPE_MISMATCH`。程序强制停止的原因优先保留，即使模型最后已经得到答案。
- `open_questions` 和 `required_inputs` 分别列出未解决的问题和需要用户提供的材料。需要补充材料时本次任务仍然结束。当前尚未接入暂停恢复和独立复核。
- `usage` 记录模型调用次数、工具申请数、实际执行数、含重试的尝试数、调查耗时和对话模型的 Token。模型即使一次申请多个工具或关停后仍申请，申请数也按实际记录。本地拒绝的操作不计为执行。某轮用量缺失时，对应汇总字段为 `null`。Embedding 和 Rerank 用量另计。

## 执行边界与故障处理

- Worker 只领取带快照的 `PENDING` 任务。同一个任务 ID 被重复投递时，只有一次能将状态更新为 `RUNNING`。客户端主动重复提交 POST 会产生新的任务 ID。
- 领取时数据库暂不可用，Celery 最多再试两次。开始调用模型后不自动重跑整单。模型 HTTP 连接和 MCP 会话在一次调查内复用，退出时一起关闭，避免同一 Worker 下次使用已关闭的事件循环。
- 工具参数校验失败时，模型会收到可修正的提示，日志中的 `attempts` 为 0。单次工具请求遇到临时故障最多重试一次。只有实际读到的原文能作为回答来源。
- 当前没有自动接管机制。数据库持续不可用或 Worker 被强制结束时，任务可能停在 `PENDING` 或 `RUNNING`。排查时先核对任务 ID 和 Worker 日志，避免重复提交产生额外费用。

## 仓库快照与文档索引

- [导入与同步](src/api/routes/repositories.py)由 [Worker](src/worker/repository_tasks.py) 在共享卷中维护裸 Git 仓库，并向 PostgreSQL 登记完整提交 SHA。后续同步不改变既有任务所查的快照。
- 源码查询直接读取该提交的 Git 对象。API 和 MCP 服务只读挂载仓库卷。可用 [源码查询接口](src/api/routes/code.py)手动复核同一版本的文件、定义和引用。
- 启用自动索引时，仓库导入成功后另行投递[文档索引任务](src/worker/document_tasks.py)。PostgreSQL 保存文档片段与索引批次，Qdrant 保存向量。[`search_docs`](src/rag/README.md) 查询该快照的生效索引，返回压缩正文和实际选中的原文区间。

## 工具边界与来源

[只读 MCP 服务](src/mcp_server/server.py)提供六个工具。Worker 负责注入固定的仓库 ID 和提交 SHA，模型只能填写查询参数。服务端检查快照登记记录，客户端再次核对响应所属版本。

| 工具 | 用途 | 结果如何使用 |
| --- | --- | --- |
| `list_files`、`search_code` | 查目录和关键词 | 缩小搜索范围 |
| `find_definition`、`find_references` | 定位 Python 定义和候选引用 | 找到值得阅读的位置 |
| `read_file` | 读取指定行号的源码或文档 | 按实际读取范围生成来源 |
| `search_docs` | 检索项目文档 | 保留选中片段的原文位置 |

只有实际读取的内容进入 `investigation.sources`。候选位置可以帮助定位，无法单独确认运行行为。错误反馈供模型调整行动，部分检索结果也可能漏掉相关文件。仓库调查不启用外部网页搜索。

## 多智能体协作规划

保留现有任务 API、Celery Worker 和 `run_workflow` 入口。计划用 LangGraph 在一次任务内协调两个 Agent。两者可以共用基础模型，各自维护消息上下文，在同一个仓库快照和任务总预算内自主选择工具。

| 阶段 | 计划交付 |
| --- | --- |
| Step 07–09 | 将关键结论关联到原文，保留反例和证据缺口，评估上下文筛选的收益（B 组）。 |
| Step 10 | 根据证据完整性、冲突和归因需求决定是否复核。证据充分的简单问题直接回答，并记录路由原因。 |
| Step 11–12 | 复核 Agent 从原问题、候选结论和原文依据出发，独立寻找反例。若缺少能改变判断的仓库证据，调查 Agent 默认定向补查一轮。只能由用户提供的运行信息则列为待确认项。 |
| Step 13 | 对比条件复核（C 组）与相同预算下的单 Agent 自检，记录纠正的错误、新引入的错误、耗时和 Token 用量，用于调整复核范围。 |

例如，调查 Agent 从原版源码确认检查点保存在进程内存中。若它据此推测某次恢复失败是由 Worker 重启引起，复核 Agent 还需检查首次执行与恢复所用的线程标识是否一致。缺少实际请求记录时，报告应区分已确认的存储机制和仍待验证的故障原因。

## 历史版本

旧版的双 Agent 写作和人工审批流程可通过[原版回放脚本](scripts/baseline.py)离线观察。新流程保留历史记录查询，升级前请在旧 Worker 仍运行时完成待处理任务，详见[启动说明](README.md)。
