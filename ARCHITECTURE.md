# AgentFlow 架构设计

[返回项目首页](README.md) · [请求时序](#一次调查如何完成) · [Agent 协作](#谁决定是否复核) · [工具与证据](#一次工具调用如何成为证据) · [文档检索](#文档如何进入调查) · [版本管理](#续查如何发布新报告) · [部署边界](#运行与部署边界)

AgentFlow 在指定 Git 提交上调查问题。调用者可以追问一段代码在哪里、一个外部操作实际走哪条分支，或者现有材料能否支持某个故障判断。系统只读被调查的仓库。对现场发生过什么，仍需结合调用者提供的记录判断。

理解系统时，先分清三个相互独立的版本。

| 对象 | 标识 | 何时改变 |
| --- | --- | --- |
| 源码快照 | `repository_id + commit_sha` | 同步仓库可能登记新提交。已创建的调查一直指向原提交。 |
| 文档索引 | `index_id` | 同一快照可重建多批索引。查询使用已发布的活动批次。 |
| 诊断报告 | `task_id + report_version` | 每次成功发布后加一。补充请求失败时保留原版本。 |

因此，**同一个任务从 V1 变成 V2，变化的是可用材料与报告内容，调查的源码版本保持不变**。要调查另一个提交，请登记新快照并创建新任务。

## 系统分工

![AgentFlow 服务、工作流和数据访问关系](assets/architecture.svg)

| 执行位置 | 负责什么 | 代码入口 |
| --- | --- | --- |
| API | 校验请求，持久化任务，投递后台工作，查询结果，巡检心跳 | [FastAPI 入口](src/api/main.py) · [任务路由](src/api/routes/tasks.py) |
| Worker | 同步 Git、构建索引、运行调查并发布报告 | [仓库导入](src/worker/repository_tasks.py) · [文档任务](src/worker/document_tasks.py) · [调查任务](src/worker/celery_app.py) |
| Worker 内的工作流 | 构造模型上下文、执行工具循环、路由和复核 | [LangGraph 工作流](src/agents/workflow.py) |
| 独立 MCP 服务 | 校验快照，读取源码和文档，按配置查询公开网页 | [工具服务](src/mcp_server/server.py) · [客户端](src/tools/mcp_client.py) |
| 持久化与队列 | PostgreSQL 保存业务状态，Git 保存对象，Qdrant 保存向量，Redis 承担 Celery 消息队列和结果后端 | [数据模型](src/database/models.py) · [Compose](docker-compose.yml) |

API 也提供[源码 HTTP 接口](src/api/routes/code.py)，供人或普通客户端直接查文件。它与 MCP 复用 [CodeTools](src/repository/code_tools.py)。
Agent 通过 MCP 调用工具。索引任务由 Worker 直接读取 Git，构建过程无需经过聊天模型或 MCP。

## 一次调查如何完成

### 先固定调查对象

1. [仓库接口](src/api/routes/repositories.py)接收公开 GitHub HTTPS 地址。`revision` 可以是分支、标签或可解析的提交，省略时跟随默认分支。仓库地址经规范化后用于识别同一仓库。
2. API 先把导入任务登记为 `IMPORTING`，再投递仓库 ID 和 `job_id`。Worker 加锁检查任务身份，忽略已失效的重复投递。
3. [GitRepository.sync](src/repository/git_provider.py#L103) 拉取 Git 对象并解析完整的 40 位 SHA，建立 `refs/snapshots/<sha>` 引用。读取时直接查裸仓库，不检出、不执行目标项目。
4. Worker 登记 `RepositorySnapshot` 并更新仓库为 `READY`。若开启 `RAG_AUTO_INDEX`，另行投递文档构建任务。源码已经可读时，文档可能仍在建索引。

仓库同步不会把正在执行的调查切换到新分支。`POST /api/v1/repositories/{id}/sync` 不带请求体会沿用上次选择，传入空对象 `{}` 则跟随默认分支。

### 再投递调查

下图省略 `/api/v1` 前缀。请求返回时，后台任务可能已经开始执行。

```mermaid
sequenceDiagram
    autonumber
    participant U as 客户端
    participant A as FastAPI
    participant D as PostgreSQL
    participant Q as Redis
    participant W as Celery Worker
    participant G as LangGraph
    U->>A: POST /tasks + prompt + snapshot
    A->>D: 校验已登记快照，创建并提交 PENDING
    A->>Q: 投递 task_id
    A-->>U: 202 + task_id
    Q->>W: 交付调查消息
    W->>D: 按任务、请求和版本领取，更新 RUNNING
    W->>G: 使用固定快照执行调查
    loop 任务运行期间
        W->>D: 独立线程更新心跳
    end
    G-->>W: 回答、来源、步骤和用量
    W->>D: 按领取条件发布报告，更新 COMPLETED
    U->>A: GET /tasks/{id}
    A->>D: 查询任务及最近一次补充请求
    A-->>U: result + investigation + agent_logs
```

**为什么先提交再投递？** API 与 Worker 使用独立数据库连接。若 Worker 先拿到消息，未提交的任务行对它不可见。
[创建任务](src/database/crud.py#L19-L29)先提交，随后 [API](src/api/routes/tasks.py#L36-L68) 用 `asyncio.to_thread` 执行同步投递。入队报错时只尝试撤回尚未被领取的任务，避免覆盖已在运行的任务。

**异步边界在哪里？** HTTP 请求等待入库和消息投递。Worker 领取后，在该任务内等待 `asyncio.run(run_workflow(...))` 完成，取得结果才执行写回。等待用户补充材料期间，上一轮已结束，不占用 Worker。

## 谁决定是否复核

[外层图](src/agents/workflow.py#L148-L319)有四个业务节点、两种 Agent 角色。LangGraph 决定节点之间的交接，LangChain 的 `create_agent` 负责每个调查阶段内部的模型与工具循环。

```mermaid
flowchart TD
    I["问题 + 固定快照"] --> R["research · 自主初查"]
    R -->|权限或快照异常| H["停止调查，限制输出"]
    R -->|正常返回| D{"router · 独立判断与校验"}
    D -->|DIRECT| F["组装报告"]
    D -->|REVIEW| V["reviewer · 独立复核"]
    V -->|ACCEPT| F
    V -->|REVISE| F
    V -->|NEED_INPUT| F
    V -->|FOLLOW_UP| B["follow_up · 一次定向补查"]
    B --> F
    V -->|权限或快照异常| H
    B -->|权限或快照异常| H
```

### 节点职责和预算

| 节点 | 输入与动作 | 工具调用预算 |
| --- | --- | ---: |
| `research` | 根据问题与快照自主选择工具，保留初稿、原文和未读线索。续查时补入已有报告和新观察。 | 首轮 6 次，续查 3 次 |
| `router` | 单独调用一次模型判断问题范围和证据缺口，再由程序校验。此节点没有工具循环。 | 0 |
| `reviewer` | 用独立提示词检查初稿和证据，按需验证反例或补读入口。 | 2 次 |
| `follow_up` | 复用调查角色，只围绕一个待核实问题查新证据，完成后结束。 | 2 次 |

**初查例子**　“这个函数返回什么”可能根据局部原文直接回答。“用户点击后一定会调用这个函数吗”需要从外部入口检查条件分支。后者即使找到了函数定义，仍缺调用路径的证据。

[路由校验](src/agents/workflow.py#L119-L145)只放行范围为 `LOCAL`、有已读来源、初查结论为 `ANSWER_READY`、没有待核实问题和未读线索的 `DIRECT` 请求。模型调用失败、输出格式无效或范围为 `FLOW` 时转交复核。

[复核结果](src/agents/reviewer_agent.py)可以是采纳初稿、完整修正、请求现场材料或指定一次补查。若应当取得新原文却只重复读取旧区间，程序可以把采纳或修正改为补查。
[区间比较与最终回答](src/agents/workflow.py#L322-L403)按文件和行号检查新增覆盖范围。补查没有获得有效依据时保留已核实的局部修正和未决问题。续查无法产生有效新版时，保留旧报告。

### 用一次真实调用看交接

[首页案例](README.md#一次真实调查)的第一轮只有初查 Agent 读到了客户端代码，模型却进一步推断了服务端状态。Router 指出证据缺口。Reviewer 读了任务接口和数据库回退逻辑，然后把“成功发布如何写回”交给定向补查。

| 阶段 | 实际读取区间 | 看到的内容 |
| --- | --- | --- |
| `research` | [demo_client.py 1–168](demo/demo_client.py#L1-L168) | 客户端轮询与展示 |
| `reviewer` | [tasks.py 1–170](src/api/routes/tasks.py#L1-L170)、[crud.py 1–155](src/database/crud.py#L1-L155) | 回执、按版本查询、失败回退 |
| `follow_up` | [celery_app.py 1–200](src/worker/celery_app.py#L1-L200)、[200–214](src/worker/celery_app.py#L200-L214) | 领取、写回、迟到结果处理 |

工作流将补查来源与初查、复核的已读区间比较。这次补查首次读到了 Worker 的写回代码，因此有新增证据。只对同一个已读区间发起新调用，即使调用 ID 改变，也不会算作新证据。
本轮没有读取数据库上下文管理器，报告保留了事务语义的疑问。开发者继续查看 [get_sync_db](src/database/connection.py#L67-L84) 可核对正常退出时提交、异常时回滚的实际实现。

## 一次工具调用如何成为证据

### 从服务发现到结果校验

每轮任务在 [workflow_session](src/agents/workflow.py#L469-L507) 中建立 MCP 会话和模型 HTTP 客户端。不同阶段共用本轮连接和快照，但分别构造消息。退出上下文时连接关闭，下一次 Worker 调用会使用新的事件循环和客户端。

```mermaid
sequenceDiagram
    participant W as 工作流
    participant A as Agent
    participant T as ToolManager
    participant C as MCP Client
    participant S as MCP Server
    W->>C: 打开 repository_client
    C->>S: initialize
    C-->>W: 返回已初始化的会话
    W->>T: 传入会话与快照，调用 discover
    T->>C: list_tools
    C->>S: list_tools
    S-->>C: 工具描述与参数
    C-->>T: 返回工具列表
    T-->>W: 过滤权限，隐藏快照参数
    W->>A: 传入工具描述与运行时上下文
    A->>T: 工具名、参数、调用 ID
    T->>T: 校验参数，按工具声明注入快照
    T->>C: call_tool
    C->>S: Streamable HTTP
    S-->>C: CallToolResult
    C-->>T: structuredContent
    T->>T: 校验名称、状态与快照
    T-->>A: ToolMessage
```

以读取 `src/api/routes/tasks.py` 为例，模型只需要指定路径和行号。应用把 `repository_id` 和 `commit_sha` 注入调用，在返回时核对同一范围。工具不接受模型额外传入的隐藏字段。
网页工具没有快照参数，返回值必须标记为外部来源。

- [MCP Server](src/mcp_server/server.py) 使用 FastMCP 注册工具，同步仓库操作在线程中执行。服务端将业务结果 `ToolExecutionResult` 封装为协议层的 `CallToolResult`。
- [ToolManager](src/tools/manager.py) 根据允许列表和工具声明构造可见参数，检查缺失字段、类型和范围。临时故障最多额外尝试一次。参数问题反馈给模型修正。
- [调查中间件](src/agents/research_agent.py#L45-L166) 每轮最多执行模型请求的第一个工具，拦截重复动作。预算用尽时留一次无工具的收尾机会。权限拒绝或快照不匹配时直接停止。

### 哪些结果能进入报告

| 工具 | 返回内容 | 在调查中的用途 |
| --- | --- | --- |
| `list_files` | 文件路径和分页位置 | `location`，缩小范围 |
| `search_code` | 区分大小写的字面量命中和单行预览 | `location`，定位候选代码 |
| `find_definition` · `find_references` | Python AST 定义或候选引用 | `location`，需要再读实现 |
| `read_file` | 实际返回的正文、路径、首尾行和链接 | `source`，可进入报告来源 |
| `search_docs` | 文档摘录及 `selected_ranges` | `source`，按实际抽取区间引用 |
| `web_search` | 公开网页标题、地址和摘要 | `reference`，只作外部参考 |

无命中和错误归为 `feedback`。工具的 `partial` 表示返回可能不完整，仍可能包含有效原文。无法通过空搜索证明一个功能在整个仓库中不存在。

[tool_message](src/tools/manager.py#L22-L113) 把模型需要的反馈放进 `ToolMessage.content`，把来源、类型和调用统计放进 `artifact`。
[调查结果提取](src/agents/research_agent.py#L211-L281)只将 `source` 的实际位置汇入 `investigation.sources`。同一工具在不同阶段可能重复执行，按 `stage + call_id` 将引用与 `agent_logs` 关联。

> 来源记录说明系统实际读过哪些内容。模型对这些内容的解释可能有误。核对关键结论时，沿着来源链接检查入口、条件和实际执行分支。

### 上下文的生命周期

| 结构 | 生命周期 | 保存内容 |
| --- | --- | --- |
| `ToolContext` | 一轮调查 | 不可变仓库 ID 和完整 SHA |
| `ToolManager` | 一轮调查 | MCP 会话、可用工具、参数声明和注入范围 |
| Agent 消息 | 单个调查阶段 | 当前角色提示词、模型回复和工具反馈 |
| `WorkflowState` | 一次图执行 | 问题、续查材料、各阶段报告、证据、线索和统计 |
| `Task` / `TaskRound` | 跨轮次 | 当前报告、历史版本、请求状态和脱敏摘要 |

[阶段间交接](src/agents/workflow.py#L69-L116)会单独组织已读原文、待核对初稿、问题和未读线索。各阶段不会接收上一阶段的完整对话。

## 文档如何进入调查

`search_docs` 检索当前快照的 Markdown 文档。源码主要通过 Git 和 Python AST 定位。一次仓库调查可以完全通过源码工具完成，只有模型选择文档工具时才会进入在线检索路径。

### 写入路径

```mermaid
flowchart LR
    S["Git 快照"] --> M["Markdown 解析与清洗"]
    M --> C["按结构和预算分块"]
    C --> P["PostgreSQL 原文与行号"]
    C --> E{"可复用向量？"}
    E -->|是| Q["Qdrant 向量与标识"]
    E -->|否| B["批量 Embedding"]
    B --> Q
    P --> V["校验数量，发布活动批次"]
    Q --> V
```

1. [文档扫描](src/rag/processor.py)从固定快照读取 `.md` 和 `.markdown` 文件，排除构建产物、依赖目录和实验材料等。文件不可读或超限时记录原因。
2. [分块器](src/rag/chunker.py)按标题层级和 Markdown 块组织内容，兼顾代码、列表与表格边界。目标 384 Token，上限 512，重叠预算 48，使用 `cl100k_base` 估算。过长的单行会单独记录。
3. [DocumentChunk](src/rag/schemas.py)把原文、清洗正文和检索前缀分开。向量输入使用 `prefix + body.strip("\n")`。仓库 ID、SHA 和片段 ID 不拼进模型输入。
4. [索引器](src/rag/indexer.py#L77-L132)按模型版本和检索文本计算 `embedding_hash`，在同仓库同向量版本内查找可复用的向量。校验已有向量后，仅为缺失的唯一输入调用 Embedding，每批最多 10 条。
5. 每批先写 Qdrant，再写 PostgreSQL 中的文档记录和进度。[发布前](src/rag/indexer.py#L174-L214)分别核对向量数与片段数，在数据库事务中切换活动批次。两个存储之间没有跨库事务，检索端只选择已经发布的批次。

**为什么要同时存原文与清洗后的正文？**

| 字段 | 用途 |
| --- | --- |
| `content` | 保留原始正文，用于核对文本摘要和原文区间 |
| `body` | 已移除噪音的检索正文。被清洗掉的行保留空位，便于映射回原始行号 |
| `prefix` | 提供必要的文件路径和标题上下文 |
| `layout` | 保存块边界，抽取证据时识别代码块、表格等结构 |
| `chunk_id` | 绑定快照、位置、正文摘要和分块结构，回查时再校验 |
| `embedding_hash` | 标识实际向量输入与模型版本，供建库复用和检索校验 |

[Qdrant](src/rag/vector_store.py) 的点 ID 由 `index_id` 和 `chunk_id` 共同生成。随向量写入的 payload 只含 `repository_id`、`commit_sha`、`index_id`、`chunk_id` 和 `embedding_hash`。多个批次能并存，相同文本也能复用已有向量计算。

**新建索引不一定立即接管查询。** 如果新批次只有部分内容，而同格式的旧批次完整可用，旧批次继续服务。
[索引查询接口](src/api/routes/repositories.py#L155-L170)同时返回最近一次构建的 `index_id` 和当前生效的 `active_index_id`。替换成功后，由 [Celery 清理任务](src/worker/document_tasks.py)在保护期后回收适用的旧批次。

### 查询路径

```mermaid
flowchart TD
    Q["查询 + 快照"] --> I["选择活动索引"]
    I --> A{"查询特征"}
    A -->|精确路径或符号| K["关键词检索"]
    A -->|短技术短语| P{"关键词唯一且完整命中？"}
    P -->|是| K
    P -->|否| H["BM25 + 向量召回"]
    A -->|其他问题| H
    K --> V["校验片段与来源"]
    H --> F["RRF 融合排名"]
    F --> V
    V --> D{"混合路径且有足够候选？"}
    D -->|是| R["外部重排，失败沿用融合顺序"]
    D -->|否| C["去重与本地证据抽取"]
    R --> C
    C --> T["正文、选中行区间、降级信息"]
```

[DocumentRetriever](src/rag/retriever.py#L295) 的 MCP 默认路径使用 `auto`，最多返回 3 条，拼接上下文预算为 1200 Token。该预算只约束这次工具返回的文档上下文。

- **召回**。精确符号可绕过向量服务。短技术短语先看关键词结果。对于混合查询，[BM25](src/rag/keyword.py) 与向量召回提供不同的候选顺序。默认向量阈值为 0.40，可通过 `RAG_MIN_VECTOR_SCORE` 配置。
- **融合与验证**。[RRF](src/rag/retriever.py#L45-L52) 把每路的 `1 / (10 + 排名)` 相加，排名从 1 开始。系统再回查 PostgreSQL 的候选行，校验活动批次、片段身份、正文与向量输入摘要，并检查技术名约束。
- **条件重排**。默认混合路径有至少两个不同的有效候选时，选取最多 8 条交给[重排服务](src/rag/reranker.py)。重排返回相关性得分，原文和引用由本地生成。向量不可用时可保留关键词结果，重排不可用时可沿用融合顺序。
- **抽取**。[压缩器](src/rag/compressor.py)在本地选取证据。常规检索不重新读取 Git 或再次分块。`matches[].content` 保留完整片段，`selected_ranges` 描述实际进入上下文的区间，二者范围可能不同。

没有活动索引时返回 `INDEX_NOT_READY`，分块版本不兼容时返回 `REINDEX_REQUIRED`。无命中、服务异常、降级和截断需要分别处理。具体状态和重建操作见[文档检索说明](src/rag/README.md)。

### 查询缓存

[进程内缓存](src/rag/cache.py)使用 TTL 和 LRU，同键并发查询共享一次计算。进程重启后缓存清空，不依赖 Celery 的 Redis。

| 内容 | 有效期 | 复用边界 |
| --- | ---: | --- |
| 查询向量 | 30 分钟 | 同仓库、模型版本和相同向量输入，允许跨提交 |
| 召回候选 | 5 分钟 | 细分到提交、索引批次、检索配置、模式和问题 |
| 重排分数 | 10 分钟 | 进一步区分重排配置、问题和有序候选文本 |

## 续查如何发布新报告

用户提交现场材料时，系统为原任务登记一次新的 `TaskRound`。Worker 从数据库重建上下文并重新执行工作流，无需让上一轮图或模型会话一直驻留在内存中。

### 请求与报告状态

```mermaid
flowchart TD
    V["已有报告 Vn"] --> A{"可补充且版本匹配？"}
    A -->|否| X["拒绝新请求，原报告可读"]
    A -->|是| P["登记请求，任务进入 PENDING"]
    P -->|领取| R["RUNNING · 同一快照续查"]
    P -->|入队失败且尚未领取| E["本次请求 FAILED，保留 Vn"]
    R -->|异常或失去心跳| E
    R -->|通过写回条件| S["归档 Vn，发布 Vn+1"]
    E --> C["主任务恢复 COMPLETED"]
    S --> C
```

[补充接口](src/api/routes/tasks.py#L71-L117)与[任务预留逻辑](src/database/crud.py#L53-L107)共同处理并发、重试和投递失败。

| 输入 | 约束 | 作用 |
| --- | --- | --- |
| `request_id` | UUID，同一次网络重试保持不变 | 已登记请求优先按 ID 查回执，相同任务、版本和内容不重复投递 |
| `expected_version` | 新请求必须匹配当前已发布版本 | 避免把基于旧报告的补充应用到新版本 |
| `content` | 非空，最多 8000 字符，提交前先脱敏 | 传递复现步骤、错误信息、运行环境等新增观察 |

请求 ID 已用于不同任务、版本或材料时返回 409。同一任务已有活动请求或已达到版本上限时也拒绝新请求。当前上限为 V4，即首次发布后最多成功补充三次。
补充材料经过[基础脱敏](src/shared/redaction.py)后供 Worker 领取，消息队列中只传任务与请求标识。

### 哪些信息进入下一轮

[Worker](src/worker/celery_app.py#L40-L61)按版本顺序收集历史现场摘要，合并重复的文件区间，保留最近一次确认该区间的版本号。模型收到上一版回答、历史定位线索、待确认事项、此前观察摘要和新增材料。历史位置只供定位，本轮新读的原文另行记录。

| 工具范围 | 首次调查 | 补充调查 |
| --- | --- | --- |
| 五项源码工具 | 可用 | 可用 |
| `search_docs` | 可用，取决于快照索引是否就绪 | 关闭 |
| `web_search` | 由配置决定，默认关闭 | 关闭 |

续查通过 [ToolManager 的允许列表](src/tools/manager.py#L116-L126)限制可见工具，降低现场材料被拼入网页、向量或重排请求的风险。补充内容仍会发送到配置的聊天模型。请勿在问题或补充材料中提交凭证、个人信息和内部敏感日志。

### 如何确认本轮是否成功

读取 `GET /api/v1/tasks/{task_id}` 时，先看主任务状态，再匹配最近一次补充请求与版本号。

| 想知道什么 | 应核对的字段 |
| --- | --- |
| 后台是否还在执行 | `status` 为 `PENDING` 或 `RUNNING` |
| 这次请求是否发布了新版 | `last_supplement.request_id` 匹配回执，请求状态为 `COMPLETED`，`report_version` 达到回执的 `target_version` |
| 为什么还在显示旧版 | 查询参数是否指定了旧版本，最新请求是否为 `FAILED`，以及 `last_supplement.error` |
| 模型是否还需要现场信息 | `investigation.stop_reason`、`open_questions`、`required_inputs` |
| 这一版修改了什么 | `investigation.diagnosis_update` 中的 `base_version`、`observation_summary` 和 `change_reason` |
| 还能否继续补充 | 不指定版本时读取 `can_supplement` 和 `remaining_supplements` |

成功时，[发布事务](src/worker/celery_app.py#L173-L199)写入最新答案与调查摘要，报告版本加一，在对应请求的 `previous_report` 中归档上一版并清空补充正文。
失败时，[回退逻辑](src/database/crud.py#L110-L133)记录本次请求的错误，恢复旧报告的可读状态，不消耗成功次数。

[按版本查询](src/api/routes/tasks.py#L120-L170)读取已发布内容。`?version=1` 在新版生成期间仍可查 V1。若当前只发布到 V1，查询 `?version=2` 会得到 404。

## 异常处理与可观测性

### 谁能写回结果

[Worker 领取任务](src/worker/celery_app.py#L90-L130)时，SQL 条件同时检查任务 ID、活动请求 ID、起始报告版本和 `PENDING` 状态。只有成功更新到 `RUNNING` 的 Worker 才进入调查。发布结果时再次核对同一组条件和运行状态。

| 情况 | 系统行为 |
| --- | --- |
| 队列重复投递 | 已经领取或已经结束的任务无法再次通过条件更新 |
| 领取时数据库暂不可用 | 对特定连接和连接池异常执行退避重试，每次重新检查领取条件 |
| 工具临时超时 | 工具层可重试一次，未恢复则把错误反馈给 Agent |
| 节点未处理的异常传到 Worker | 首次调查失败写入 `FAILED`，续查失败时保留上一版。Worker 不自动重跑整轮调查 |
| Worker 失联 | API 巡检回收失去心跳的 `RUNNING` 任务，迟到结果无法通过写回条件 |

[心跳线程](src/worker/celery_app.py#L77-L88)每 30 秒尝试写入数据库。[API 巡检](src/api/main.py#L23-L48)调用 [recover_stalled_tasks](src/database/crud.py#L136-L155)，心跳超过 5 分钟未更新时按本轮失败处理。
这个时间窗口衡量心跳新鲜度。模型调用耗时长，只要心跳仍在更新就可以继续执行。处于 `PENDING` 的任务不在该巡检范围内。

**如何解读超时？** “Worker 心跳超时”能说明数据库中的心跳过期。若要进一步区分进程退出、数据库连接故障和心跳写入异常，需要核对同一任务在相同时间段内的 Worker 日志、进程状态与数据库记录。

### 一份报告如何核对

1. 看 `result` 和 `investigation.stop_reason`，区分已回答、证据不足、需要补充和强制终止。
2. 若经过复核，比较 `investigation.collaboration.initial_answer`、`review` 和最终答案。`follow_up` 记录本轮是否执行过定向补查。
3. 将 `investigation.sources` 的 `stage + call_id` 与工具步骤匹配，再打开固定提交链接阅读原文。`previous_sources` 给出历史线索。
4. 查看 `investigation.usage` 和续查时的 `cumulative_usage`。模型调用、工具申请、真正发出的工具调用和含重试的尝试次数分别计数。

[用量统计](src/agents/research_agent.py#L283)保留聊天模型返回的 Token 计数，缺失时使用 `null`。该计数不含向量、重排或外部搜索服务费用。调查耗时包含会话准备与执行，不含排队和等待用户补充的时间。

[业务日志](src/shared/logger.py)记录任务事件。报告中的 `agent_logs` 只保存工具名、调用 ID、阶段、结果类型、状态、尝试次数、耗时和错误码等字段，不写入整段工具原文。定位失败时可以结合 `docker compose logs worker api repository-mcp`。

## 运行与部署边界

[Dockerfile](Dockerfile) 使用 Python 3.13 和 uv 分阶段构建，预先缓存分词词表。[Compose](docker-compose.yml) 通过不同启动命令运行 API、Worker、初始化任务和 MCP 服务。

| 服务 | 运行方式与权限 |
| --- | --- |
| `api` | 启动时建表并启动心跳巡检。仓库卷只读。宿主机入口为 `127.0.0.1:8000`。 |
| `worker` | 默认 `--pool=solo` 串行执行，写入 Git 仓库卷、PostgreSQL 和 Qdrant。通过只读凭证卷访问 MCP。 |
| `mcp-init` | API 健康后运行一次。生成服务凭证并配置 PostgreSQL 读者角色，成功后退出。 |
| `repository-mcp` | Compose 内网地址 `http://repository-mcp:8001/mcp`，使用 Bearer 凭证、只读仓库卷及数据库读者账号。 |
| `db` · `redis` | 本机端口分别为 5432、6379，仅绑定回环地址。业务报告从 PostgreSQL 查询。 |
| `qdrant` | 通过 Compose 内网查询，默认不发布宿主机端口。当前部署没有为向量库单独划分读写账号。 |

### 数据存放位置

| 位置 | 内容 |
| --- | --- |
| `repositories` · `repository_snapshots` | 仓库 URL、导入状态、分支与标签、已经登记的提交及文件数 |
| `document_indexes` · `document_chunks` | 索引批次、活动标识、模型信息、文档原文与分块结构 |
| `tasks` · `task_rounds` | 最新报告、调查摘要、补充请求与历史报告 |
| `repository_data` · `qdrant_data` | Git 裸仓库和向量集合 |
| `mcp_credentials` | 初始化服务生成的令牌与数据库读者凭证 |

### 使用边界

- **只读源码调查**。当前入口接收公开 GitHub 仓库。对目标项目执行静态读取，不运行它的测试、安装脚本或业务代码。Python 符号工具给出语法候选，动态绑定与实际调用关系仍需结合上下文核对。
- **有限读取**。[Git 访问层](src/repository/git_provider.py)限制仓库缓存 256 MiB、快照 25,000 个条目、单文件 512 KiB，并过滤敏感路径、符号链接和子模块。[源码工具](src/repository/code_tools.py)单次最多读 200 行、16,000 字符，搜索最多扫描 60 个候选文件。需要时按 `next_line` 或新范围继续读取。
- **本地开发部署**。当前 Compose 适合本机使用。MCP 的凭证只保护工具服务，FastAPI 入口没有面向多租户的身份与资源授权。对外部署前需单独设计访问控制、密钥管理和数据保留策略。

## 开发导航

| 你想改动的部分 | 建议阅读顺序 |
| --- | --- |
| 新增只读仓库工具 | [MCP 注册](src/mcp_server/server.py) → [允许列表、作用域和反馈分类](src/tools/manager.py) → [协议测试](tests/test_mcp_tools.py) |
| 改变复核条件 | [路由与图边](src/agents/workflow.py) → [复核输出约束](src/agents/reviewer_agent.py) → [工作流测试](tests/test_workflow.py) |
| 调整分块与召回 | [分块](src/rag/chunker.py) → [索引发布](src/rag/indexer.py) → [召回与抽取](src/rag/retriever.py) → [检索实验](experiment/retrieval/README.md) |
| 修改多轮诊断 | [任务接口](src/api/routes/tasks.py) → [请求预留和回退](src/database/crud.py) → [报告发布](src/worker/celery_app.py) → [端到端测试](tests/test_e2e.py) |

单 Agent 对照运行由[实验脚本](experiment/repository/run.py)在初查后中断，正式任务入口始终按图的路由执行。实验数据、评判规则与运行结果留在 [experiment](experiment) 中。
