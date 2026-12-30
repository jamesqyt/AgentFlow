# Step 04-D5 · 跨仓库文档检索评测

[本轮报告](REPORT.md)包含 11 轮实验和漏检题号。[快照清单](repositories.json)固定 6 个公开仓库的提交和 7 份 Markdown 的 SHA-256，共 112 个片段。
每仓 20 题。[开发集](dev.jsonl)包含上游 AgentFlow 的原 20 题以及 Rich、python-dotenv、qdrant-client。
锁定配置后用 redis-py 和 uv 的 [40 道验收题](holdout.jsonl)跑一次 auto。未根据验收题调参。

每题绑定一个仓库和提交。共 45 道中文题、31 道英文题、7 道标识符题、10 道多证据题、27 道无答案题。
`evidence_groups` 记录文件路径与起止行号，从 1 开始，包含两端。组内任选一处，完整命中需要覆盖每一组。
评分只认最终 `selected_ranges` 包含的证据。无答案指清单文档中没有依据。只有 `empty` 能计为正确拒答。

## 最终结果

- 保留自动路由和重排。开发集路由把查询向量调用从 80 次降至 70 次。加重排后首条命中从 47/59 升至 55/59，P50 从 220 增至 405 毫秒。中文单证据题从 24/29 升至 27/29，独立验收同类题命中 13/16。
- 保留 1200 Token 预算。压到 512 时首条命中不变，但 30 题出现截断，qdrant-17 缺了一组证据。开发集默认压缩只节省 87/31059 Token，动态 Top-K 没有触发。
- 同进程重复相同的 80 题时，外部模型请求从 116 次降到 0 次。此结果仅反映重复查询的缓存效果。
- 验收集 30/34 道正例找齐证据，6/6 道负例正确返回空结果。redis-06、uv-01 返回空，uv-02、uv-03 返回的片段缺少标注行。后续优先复查这四题的候选召回和证据定位。

## 复测

在项目根目录使用已安装依赖的 Python 3.13 环境。为本次评测准备独立 PostgreSQL 数据库 `agentflow_eval` 和独立 Qdrant 实例。
在当前 PowerShell 会话设置 `DATABASE_URL` 和 `QDRANT_URL` 指向它们。脚本检查库名和向量库地址是否已配置，无法自动判断向量库是否与业务共用。
模型配置从环境变量及本地 `.env` 读取。建索引和在线查询按需调用外部 API，会产生费用。纯关键词对照和缓存命中不额外请求模型。

```powershell
python -m experiment.retrieval.runner --validate
python -m experiment.retrieval.runner --prepare
foreach ($mode in 'keyword','vector','hybrid','route','rerank','compress') {
    python -m experiment.retrieval.runner --mode $mode
}
python -m experiment.retrieval.runner --mode auto --repeat 2
python -m experiment.retrieval.runner --budget 512
python -m experiment.retrieval.runner --workers 1
python -m experiment.retrieval.runner --dataset holdout
python -m experiment.retrieval.runner --report .venv/d5/results/report.md
```

`--validate` 缺少本地文档时从 GitHub 下载固定版本到 `.venv/d5/docs`，校验摘要、行号和题集划分。
`--prepare` 复用项目建索引逻辑。逐题结果默认写入 `.venv/d5/results`，同名实验覆盖。不同配置请用不同 `--output` 目录，生成报告时指定相同目录。
每种策略单独启动进程。D5 的 hybrid 强制双路召回，route、rerank、compress、auto 依次加入路由、重排、压缩和动态 Top-K。
auto 直接调用业务检索器。其他组由 `runner.py` 的 `experiment()` 在评测进程中临时替换对应步骤，退出时恢复。
替换对进程内的线程可见，请勿在 API 或 Worker 进程中运行评测，也不要在同一进程并发混跑不同策略。

本轮使用真实 PostgreSQL、Qdrant、Embedding 和 Rerank 服务。仅将 Git 文件枚举与读取替换为已校验的固定文档。
延迟计量范围为 `DocumentRetriever.search`，不含真实 Git I/O、MCP、Celery 和最终回答生成。结果仅适用于这组文档的证据检索。

## 单仓库检查

如果只想检查证据行号和重复查询缓存，先为[清单](repositories.json)中的 `agentflow` 快照（提交 `f86a629`）构建索引。在能访问对应数据库和向量服务的环境中运行以下命令，将占位符替换为本机登记的仓库 ID。

```powershell
python -m experiment.retrieval.check <仓库UUID> --mode auto --repeat 2
```

该命令使用 [check.py](check.py) 中的 20 道题，可能调用外部向量和重排服务。业务接口和单条查询示例见[文档检索说明](../../src/rag/README.md)。
