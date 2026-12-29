# AgentFlow 架构

AgentFlow 用 LangGraph 协调调查和复核两个 Agent。调查 Agent 先读源码与文档，独立路由决定是否启动复核。复核 Agent 可以修正答案，或请调查 Agent 定向补查一轮。详见[多智能体协作](#多智能体协作)。

## 当前实现

一次调查固定一个公开 GitHub 仓库和一次提交。用户提交问题，FastAPI 保存任务，Celery Worker 在后台执行工作流。模型决定下一步查什么，应用负责限定仓库、版本和可用工具。

```mermaid
flowchart LR
    User[Swagger 或示例客户端] -->|提交与查询| API[FastAPI]
    API -->|任务及快照| DB[(PostgreSQL)]
    API -->|任务 ID| Broker[(Redis)]
    Broker --> Worker[Celery Worker]
    Worker -->|保存调查结果| DB
    Worker -->|run_workflow| Agent[LangGraph 工作流]
    Agent <-->|问题与工具反馈| Model[对话模型]
    Agent <-->|ToolManager| MCP[只读 MCP 服务]
    MCP --> Git[(Git 仓库卷)]
    MCP --> DB
    MCP --> Vector[(Qdrant)]
```

## 从请求到回答

1. [任务路由](src/api/routes/tasks.py)接收 `prompt` 和 `snapshot`。[数据库操作](src/database/crud.py)确认 `repository_id + commit_sha` 已登记，写入 `PENDING` 并提交事务。消息投递成功后，API 返回 HTTP 202 和任务 ID。
2. [Celery Worker](src/worker/celery_app.py) 领取 `execute_workflow(task_id)`，从数据库读取问题和快照，将任务标为 `RUNNING`。Worker 等待 [run_workflow](src/agents/workflow.py) 执行结束，提交请求的客户端可随时查询状态。
3. LangGraph 的 `StateGraph` 编排初查、路由、复核和补查。两个 Agent 通过 LangChain 的 `create_agent` 各自运行[工具调用循环](src/agents/research_agent.py)，共用一个 [ToolManager](src/tools/manager.py) 和一次 MCP 会话。工具只发现一次。
4. Worker 将回答、快照、来源和执行日志保存到 PostgreSQL。客户端用 `GET /api/v1/tasks/{task_id}` 获取 `result`、`investigation` 和 `agent_logs`。成功时状态为 `COMPLETED`，失败时为 `FAILED`，原因见 `investigation.error`。

[命令行直接提问](src/mcp_server/README.md)使用相同的 `run_workflow`，跳过任务入队和持久化，适合观察工具调用。验证完整 HTTP 链路时使用 [demo_client.py](scripts/demo_client.py)。

## Step 06 多轮调查

模型从用户问题和已有消息中判断还缺什么，选择一次工具调用或直接回答。程序每轮更新剩余额度，提示模型区分候选位置与原文。规划沿用本轮模型请求，没有单独的规划模型。

- 同一阶段内，程序按工具名称和补齐默认值后的参数识别重复请求。首次重复会向模型返回 `DUPLICATE_ACTION`，再次连续重复则关闭工具。修改关键词、翻页、补读不同行号和修正参数仍然允许。
- 每轮只执行第一个工具请求。连续重复或用完额度后，模型根据问题、继承的材料和本阶段已读原文收尾。初查只有候选位置时最多展示 5 个位置，不能据此确认实现。
- [A 组评测](evals/repository/README.md)调用 `run_research`，在同一张图的初查节点后停止，保留该阶段的停止原因。任务 API 默认走完整工作流。

## 执行边界与故障处理

- Worker 只领取带快照的 `PENDING` 任务。同一个任务 ID 被重复投递时，只有一次能将状态更新为 `RUNNING`。客户端主动重复提交 POST 会产生新的任务 ID。
- 领取时数据库暂不可用，Celery 最多再试两次。开始调用模型后不自动重跑整单。模型 HTTP 客户端的连接超时为 10 秒，读取超时为 180 秒，SDK 不自动重发。模型连接和 MCP 会话在一次调查内复用，退出时一起关闭。
- 工具参数校验失败时，模型会收到可修正的提示，日志中的 `attempts` 为 0。单次工具请求遇到临时故障最多重试一次。只有实际读到的原文能作为回答来源。
- 当前没有自动接管机制。数据库持续不可用或 Worker 被强制结束时，任务可能停在 `PENDING` 或 `RUNNING`。排查时先核对任务 ID 和 Worker 日志，避免重复提交产生额外费用。

## 仓库快照与文档索引

- [导入与同步](src/api/routes/repositories.py)由 [Worker](src/worker/repository_tasks.py) 在共享卷中维护裸 Git 仓库，并向 PostgreSQL 登记完整提交 SHA。后续同步不改变既有任务所查的快照。
- 源码查询直接读取该提交的 Git 对象。API 和 MCP 服务只读挂载仓库卷。可用 [源码查询接口](src/api/routes/code.py)手动复核同一版本的文件、定义和引用。
- 启用自动索引时，仓库导入成功后另行投递[文档索引任务](src/worker/document_tasks.py)。PostgreSQL 保存文档片段与索引批次，Qdrant 保存向量。[`search_docs`](src/rag/README.md) 查询该快照的生效索引，返回压缩正文和实际选中的原文区间。

## 工具边界与来源

[只读 MCP 服务](src/mcp_server/server.py)注册六个仓库工具和一个公开搜索工具。Worker 根据 MCP 参数声明隐藏并注入仓库 ID 和提交 SHA。仓库工具必须包含完整快照，服务端检查登记记录，客户端再次核对响应所属版本。外部搜索不接收快照参数。

| 工具 | 用途 | 结果如何使用 |
| --- | --- | --- |
| `list_files`、`search_code` | 查目录和关键词 | 缩小搜索范围 |
| `find_definition`、`find_references` | 定位 Python 定义和候选引用 | 找到值得阅读的位置 |
| `read_file` | 读取指定行号的源码或文档 | 按实际读取范围生成来源 |
| `search_docs` | 检索项目文档 | 保留选中片段的原文位置 |
| `web_search` | 可选，搜索公开网页 | 标记为 `reference`，仅为当前调用阶段提供外部参考 |

只有实际读取的仓库原文进入 `investigation.sources`。候选位置可以帮助定位，无法单独确认运行行为。错误反馈供模型调整行动，部分检索结果也可能漏掉相关文件。`ENABLE_WEB_SEARCH=true` 时，模型自主选择是否搜索公开资料。网页不参与新原文判定，也不作为已读原文传给其他阶段。

## 多智能体协作

各节点共用基础模型，分别构造消息。初查提取 `ToolMessage` 中标记为 `source` 的正文，连同文件位置、原问题、候选答案和未解决的问题交给路由与复核。路由可以附带一个需要查原文的问题 `check`。复核不继承路由理由或完整调查历史。工具原文只在本次工作流内传递，来源和工具记录用 `stage` 与 `call_id` 对应。

| 阶段 | 执行规则 | 工具执行上限 | 模型调用上限 |
| --- | --- | ---: | ---: |
| 初查 `research` | 自主查询当前快照，生成初稿及证据缺口 | 6 | 7 |
| Step 10 路由 `router` | 独立判断并给出理由。`DIRECT` 直接返回。`REVIEW`、路由调用失败或输出无效时进入复核 | 0 | 1 |
| Step 11 复核 `reviewer` | [复核 Agent](src/agents/reviewer_agent.py) 检查原文或自主寻找反例 | 2 | 3 |
| Step 12 补查 `follow_up` | 调查 Agent 围绕一个缺口定位并阅读新依据，一轮后结束 | 2 | 3 |
| 全部阶段 | 各阶段额度独立，工具网络重试另计 | **10** | **14** |

路由模型在同一次调用中区分局部事实（`LOCAL`）和执行路径、跨层影响、现场归因等问题（`FLOW`）。只有局部事实、已读到原文、初稿可交付且最后一次查找没有留下未读线索时，工作流才接受 `DIRECT`。例如，图里有清理函数，仍需复核外部操作能否进入这条分支。若最后一次搜索留下未读位置，交接时最多附上五个路径和行号，供下一阶段定位。

复核结果为 `ACCEPT` 时保留初稿，`REVISE` 提交修正版，`NEED_INPUT` 说明还需哪些现场材料。无效复核结果标为 `INVALID`。复核可直接依据继承的原文纠错。若复核主动查证，工作流还会检查以下情况。

- 存在明确的待核实问题、初查留下未读线索或没有取得原文时，复核需要读到新原文才能确认或改写初稿。
- 复核最终停在空搜索或未读位置时，转为 `FOLLOW_UP`。若仅重复定位到已读位置且没有上述缺口，可以确认原结论。单靠重复读取或定位不能支持新的改写。
- 复核同时提交修正版和仍需在仓库内核实的 `open_questions`，且没有索要现场材料时，优先补查第一项。

只有 `FOLLOW_UP` 触发一次补查。按文件路径和实际读取的行区间判断是否有新原文，换调用 ID 或重读已覆盖的区间都不算新增。若补查有新原文、有效正文并明确列出了剩余问题，使用更新后的清单。补查没有新依据、停在未核实的查找或缺少正文时，保留有效的局部修正与待确认项，合并材料需求。程序只能核对阅读范围，证据是否足以支持结论仍需要判断。

### 如何读任务详情

- `investigation.collaboration` 记录路由决定和理由。进入复核时可以对照 `initial_answer`、`review` 和最终的 `result`，通过 `follow_up` 查看是否补查。
- `collaboration.stages` 记录各阶段用量和可用的停止原因。例如 `research.stop_reason` 为 `BUDGET_EXHAUSTED` 或 `REPEATED_ACTION` 时，初查已停止使用工具，后续仍可复核和补查。
- `investigation.stop_reason` 表示最终回答的状态。`ANSWER_READY` 表示已有回答，`INSUFFICIENT_EVIDENCE` 表示证据不足，`NEEDS_USER_INPUT` 表示仍需现场材料。后两者也可正常完成任务。待确认问题见 `open_questions`，所需材料见 `required_inputs`。当前没有暂停恢复。
- 权限拒绝（`ACCESS_DENIED`）或快照不一致（`SCOPE_MISMATCH`）会终止整个工作流，覆盖最终停止原因。此时省略初稿、路由及复核意见，并清空来源。
- `investigation.usage` 汇总含独立路由在内的模型调用次数、工具申请数、实际执行数、含重试的尝试数、耗时和对话模型 Token。某轮用量缺失时，对应汇总字段为 `null`。Embedding 和 Rerank 用量另计。

Step 07–09 的原文引用、上下文筛选、证据缺口和执行记录已并入协作流程，暂缓独立 B 组评测。Step 13 计划将条件复核（C 组）与相同预算下的单 Agent 自检对比，统计漏复核、纠错、新增错误、耗时和 Token 用量。

## 历史版本

旧版的双 Agent 写作和人工审批流程可通过[原版回放脚本](scripts/baseline.py)离线观察。新流程保留历史记录查询，升级前请在旧 Worker 仍运行时完成待处理任务，详见[启动说明](README.md)。
