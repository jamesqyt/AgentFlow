# 04-C / 04-D 检索校准记录

## 04-D5 跨仓库评测

[本轮报告](REPORT.md)包含 11 轮实验和漏检题号。[快照清单](repositories.json)固定 6 个公开仓库的提交和 7 份 Markdown 的 SHA-256，共 112 个片段。
每仓 20 题。[开发集](dev.jsonl)包含上游 AgentFlow 的原 20 题以及 Rich、python-dotenv、qdrant-client。
锁定配置后用 redis-py 和 uv 的 [40 道验收题](holdout.jsonl)跑一次 auto。未根据验收题调参。

每题绑定一个仓库和提交。共 45 道中文题、31 道英文题、7 道标识符题、10 道多证据题、27 道无答案题。
`evidence_groups` 记录文件路径与起止行号，从 1 开始，包含两端。组内任选一处，完整命中需要覆盖每一组。
评分只认最终 `selected_ranges` 包含的证据。无答案指清单文档中没有依据。只有 `empty` 能计为正确拒答。

### 本轮决策

- 保留自动路由和重排。开发集路由把查询向量调用从 80 次降至 70 次。加重排后首条命中从 47/59 升至 55/59，P50 从 220 增至 405 毫秒。中文单证据题从 24/29 升至 27/29，独立验收同类题命中 13/16。
- 保留 1200 Token 预算。压到 512 时首条命中不变，但 30 题出现截断，qdrant-17 缺了一组证据。开发集默认压缩只节省 87/31059 Token，动态 Top-K 没有触发。
- 同进程重复相同的 80 题时，外部模型请求从 116 次降到 0 次。此结果仅反映重复查询的缓存效果。
- 验收集 30/34 道正例找齐证据，6/6 道负例正确返回空结果。redis-06、uv-01 返回空，uv-02、uv-03 返回的片段缺少标注行。后续优先复查这四题的候选召回和证据定位。

### 复测

在项目根目录使用已安装依赖的 Python 3.13 环境。为本次评测准备独立 PostgreSQL 数据库 `agentflow_eval` 和独立 Qdrant 实例。
在当前 PowerShell 会话设置 `DATABASE_URL` 和 `QDRANT_URL` 指向它们。脚本检查库名和向量库地址是否已配置，无法自动判断向量库是否与业务共用。
模型配置从环境变量及本地 `.env` 读取。建索引和在线查询按需调用外部 API，会产生费用。纯关键词对照和缓存命中不额外请求模型。

```powershell
python -m evals.retrieval.runner --validate
python -m evals.retrieval.runner --prepare
foreach ($mode in 'keyword','vector','hybrid','route','rerank','compress') {
    python -m evals.retrieval.runner --mode $mode
}
python -m evals.retrieval.runner --mode auto --repeat 2
python -m evals.retrieval.runner --budget 512
python -m evals.retrieval.runner --workers 1
python -m evals.retrieval.runner --dataset holdout
python -m evals.retrieval.runner --report .venv/d5/results/report.md
```

`--validate` 缺少本地文档时从 GitHub 下载固定版本到 `.venv/d5/docs`，校验摘要、行号和题集划分。
`--prepare` 复用项目建索引逻辑。逐题结果默认写入 `.venv/d5/results`，同名实验覆盖。不同配置请用不同 `--output` 目录，生成报告时指定相同目录。
每种策略单独启动进程。D5 的 hybrid 强制双路召回，route、rerank、compress、auto 依次加入路由、重排、压缩和动态 Top-K。
auto 直接调用业务检索器。其他组由 `runner.py` 的 `experiment()` 在评测进程中临时替换对应步骤，退出时恢复。
替换对进程内的线程可见，请勿在 API 或 Worker 进程中运行评测，也不要在同一进程并发混跑不同策略。

本轮使用真实 PostgreSQL、Qdrant、Embedding 和 Rerank 服务。仅将 Git 文件枚举与读取替换为已校验的固定文档。
延迟计量范围为 `DocumentRetriever.search`，不含真实 Git I/O、MCP、Celery 和最终回答生成。结果仅适用于这组文档的证据检索。

## 04-D3 / D4 证据和缓存复测

已有对应快照索引时，运行 `python -m evals.retrieval.check <仓库UUID> --mode auto --repeat 2`
可在同一进程对照两轮。默认连接已配置的数据库、向量库和外部模型，可能产生费用。

同一公开快照，沿用 D1 / D2 的 SQLite、本地余弦检索和真实文档向量。查询向量从已有测试数据加载，
重排使用真实服务。一次进程内按相同顺序运行两轮 auto。每题除了检查命中的片段，还核对
`check.py` 中预先标注的关键行区间是否落在实际选取的正文范围内。

| 轮次 | Hit@1 | 关键证据 | 正确拒绝 | 向量检索 | 查询向量加载 | 重排请求 | 重排 Tokens | 上下文 Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 首轮 | 8/8 | 8/8 | 12/12 | 16 | 16 | 6 | 3808 | 3720 |
| 重复 | 8/8 | 8/8 | 12/12 | 10 | 0 | 0 | 0 | 3720 |

10 次重复向量检索来自不保留空结果的策略。原 20 题中，短文档、完整图和无法可靠局部定位的提问
都保留了原文，本组总上下文未减少。不能将下列专项样例的节省比例外推到整个项目。

另对 README 第 43–65 行的创建任务示例进行抽取。直接使用分块器和压缩器，计入 [D1] 和标题。
问题“如何通过 API 创建一个 Tutorial 类型的任务？”的完整片段为 176 Tokens，抽取第 44、53–58 行
后为 72 Tokens。预算更紧时保留 53–58 行，共 64 Tokens。“如何使用 Docker 启动项目？”
仅在示例参数中碰巧匹配 Docker，没有据此裁剪该片段。

动态 Top-K 专项使用手工指定的 3 条候选，真实重排。询问创建任务接口、LLM_API_KEY 配置时
前两名分差分别约 0.51、0.71，均提前结束。对比两个接口时保留多条。样本仅用于检查规则边界。
另在独立 PostgreSQL / Qdrant 中以模拟模型发起 10 个并发同键查询，验证向量生成、向量查询、
重排各执行 1 次，Git 原文校验执行 10 次。强制重建同一提交索引后仅复用查询向量。

## 04-D1 / D2 自动路由与跨语言重排

在下方同一公开快照、31 个片段和 20 道开发题上对比。使用真实百炼 `text-embedding-v4` 文档向量、
先前缓存的同模型查询向量及 `qwen3.7-text-rerank` 实际响应。此次对照使用 SQLite 和本地余弦相似度，
以固定 Git 版本原文进行校验。另用隔离 PostgreSQL / Qdrant 和模拟模型响应验证存储链路。

| 模式 | Hit@1 | Hit@3 | MRR@3 | 正确拒绝 | 向量查询 | 重排请求 | 重排 Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| hybrid | 6/8 | 8/8 | 0.854 | 12/12 | 16 | 0 | 0 |
| auto | 8/8 | 8/8 | 1.000 | 12/12 | 16 | 6 | 3808 |

提交任务、审批恢复的目标分别从第 2、3 位提升到第 1 位。MRR@3 仅统计正例，前三未命中计零。
重排用量来自服务返回的 total_tokens。向量查询次数包含复用缓存向量的查询。
这组样本没有体现额外的向量调用节省，亦不能作为跨仓库泛化、成本下降或线上延迟的证据。

## 运行

使用当前代码重新启动 API、Worker 和 MCP 服务，并在 Swagger 对已导入快照提交
`POST /api/v1/repositories/{repository_id}/revisions/{commit_sha}/index`，
等待 GET 显示新批次 READY。当前格式为 `markdown-v3-cl100k_base`，无须手动删除旧索引。
旧版索引与当前分块规则不一致时会返回 REINDEX_REQUIRED。

```bash
docker compose exec worker python -m scripts.demo_retrieval <仓库UUID> <完整SHA> "任务暂停之后如何进行人工审批？" --mode hybrid
```

- 默认 auto 会按需调用外部重排。keyword 只查倒排表。vector 调用向量接口。hybrid 对完整路径、独立代码标识符直接走关键词通道，其他查询并行召回。三个显式对照模式均不调用重排。
- 默认每路最多 20 个候选，最终最多 3 条。用 --top-k 和 --max-tokens 修改。
- 仅将 data.context 发送给模型。默认 1200 Tokens 预算包含证据标签和清洗后的正文，用 cl100k_base 对拼接结果整体计数。
  data.matches 保存原文、URL 和调试分数，按 label 回查，不应拼进模型上下文。外层消息包装和模型实际计费另算。
- 在线向量通道单次尝试，预算 7 秒，总等待上限 12 秒。超时后运行中的同步 I/O 可能继续到自身超时。
  partial 下的空列表不能作为没有文档的依据。timings_ms 包含快照查询、召回和证据校验等耗时。
- 检索按索引批次隔离，每次请求只读命中文件一次，从固定 Git 快照重建片段校验位置、正文和向量输入摘要。
  BM25 每进程最多保留 8 个批次和 30 万条倒排记录，超大索引只在当前查询中使用。记录数是容量近似值，不是内存字节上限。

## 修复后对照

开发环境中对下方固定的上游快照运行 `python -m evals.retrieval.check <仓库UUID>`。
需要能访问相同的已导入 Git 快照、数据库、分词资源和向量服务。直接复跑会调用外部向量接口。
现在复跑还会评测 auto，向外部重排服务发送问题和命中的文档文本。下表为 04-C 历史记录，
使用同一模型的缓存查询向量和真实 Git、PostgreSQL、Qdrant 做排序对照，未计入线上模型调用延迟。

| 模式 | Hit@1 | Hit@3 | 无答案正确拒绝 |
|---|---:|---:|---:|
| keyword | 3/8 | 3/8 | 12/12 |
| vector | 6/8 | 8/8 | 12/12 |
| hybrid | 6/8 | 8/8 | 12/12 |

在原有 10 题上补充 2 个正例和 8 个困难负例。开发样本用于调整规则，不作为独立验收成绩。
技术名开头且有较长中文诉求时，技术名用作字面限制，中文部分进入语义通道，可能漏掉缺少技术名称的文档。
混合模式创建任务和审批恢复的目标分别排第 2、3，当前未证明融合优于向量单路。

RRF 边界实验：构造两个各 20 条的排名，只有一条记录在两边都排第 20。
k 为 5、10、20、60 时，该记录分别排第 15、10、1、1。采用 10，避免末位重复命中压过单路第一。
这个参数只验证了该排序边界，后续仍要在独立样本验证。

## 修复前的阈值校准记录

公开上游 AkhileshMalthi/multi-agent-system-using-langgraph 的
`f86a629969dd67c3c9b3358c44df7183ac63a317`，仅取 README.md、ARCHITECTURE.md，共 31 个片段。
用百炼 text-embedding-v4 生成 1024 维向量。查询向量批量生成后复用，检索走真实 Qdrant 和 PostgreSQL。
以下为开发校准样本，不能据此推断其他仓库的检索质量或端到端延迟。

| 查询 | 向量最高分 | 目标段落 | 混合检索首次命中名次 |
|---|---:|---|---:|
| 任务暂停之后如何进行人工审批？ | 0.5977 | README 67–77 | 1 |
| 怎样提交一个新任务？ | 0.5717 | README 43–65 | 2 |
| 如何使用 Docker 启动项目？ | 0.5294 | README 37–41 | 2 |
| 如何配置大模型的密钥？ | 0.6122 | README 29–35 | 1 |
| 审批通过以后如何恢复工作流？ | 0.5664 | ARCHITECTURE 43–84 | 3 |
| AWAITING_APPROVAL | 0.5539 | ARCHITECTURE 43–84 | 1 |
| 如何配置支付宝支付回调？ | 0.3343 | 无 | empty |
| 怎样训练图像分类模型？ | 0.3450 | 无 | empty |
| 如何处理人脸识别？ | 0.3057 | 无 | empty |
| 怎么实现短信验证码登录？ | 0.3230 | 无 | empty |

无关问题的最高分为 0.3450，恢复工作流的目标状态图片段为 0.4126。
据此将 RAG_MIN_VECTOR_SCORE 初值设为 0.40。该值只过滤向量通道，BM25 单独召回的内容仍可入选。
提交任务时审批说明排第一，需保留为后续排序评测样例。

## 分块对照

以修改前后相同的工作区文件运行 chunk_markdown，按 cl100k_base 统计全部 retrieval_text()。
这是向量输入估算，不含缓存、反复请求及供应商分词差异。

| 文件 | v1 片段数 | v2 片段数 | v1 Tokens | v2 Tokens |
|---|---:|---:|---:|---:|
| README.md | 12 | 11 | 994 | 761 |
| ARCHITECTURE.md | 26 | 20 | 3448 | 3077 |
| src/mcp_server/README.md | 5 | 5 | 1076 | 964 |
| src/rag/README.md | 4 | 4 | 992 | 918 |
| 合计 | 47 | 40 | 6510 | 5720 |
