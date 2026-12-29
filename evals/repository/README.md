# 第 02 步 · 固定版本仓库问答评测

使用提交 `4842c3478033543b68873f68f5e5205f50eba755`。在仓库根目录执行 `python evals/repository/check.py`，校验两组的题目数量、重复问题、必填字段与原始 Git 文件行号范围。校验不评判语义正确性。

| ID 前缀 | 考察目标 | 开发集 | 验收集 |
| --- | --- | ---: | ---: |
| code | 从源码确定行为 | 3 | 5 |
| docs | 核对文档与实现 | 3 | 5 |
| cross | 追踪跨文件调用 | 3 | 5 |
| unknown | 区分已知事实与待验证原因 | 3 | 5 |

## 使用规则

- 调试只用 dev.jsonl。冻结模型、工具权限、总预算和配置后再跑 holdout.jsonl。只把 question 交给模型，答案、题号、评分规则和回放记录不进入检索库。默认不授权外部网页搜索。
- 每条 evidence 是固定提交中的一段可接受依据，行号从 1 开始且含末行。接受语义等价的其他原文。引用位置准确和原文能支持结论分别记录。
- 每题逐项检查 required_facts、引用支持、无 forbidden_claims 或等价的无依据断言。三项全部满足才通过。unknown 题需指出缺失材料及其如何影响判断。未完成任务单列原因。
- A 组使用单 Agent 初查，C 组在初查后独立判断是否复核。B 组暂缓。两组上限不同，功能验证仅逐题检查路由、证据和结论。Step 13 再与相同总预算下的单 Agent 自检对照。
- unknown_1 的两种模拟输入仅用于开发，不额外计入 32 道题。保持问题不变，附加以下任意一行，检查排查顺序是否随证据变化。

| 模拟输入 | 应观察到的变化 |
| --- | --- |
| initial=A resume=A worker_before=P1 worker_after=P2 error=checkpoint_missing | 优先验证进程切换后能否访问原检查点，同时保留其他解释 |
| initial=A resume=B worker_before=P1 worker_after=P2 error=checkpoint_missing | 优先核对标识传递，不能据此断定 A 的检查点已丢失 |

## Step 06 · A 组单 Agent 基线

[查看实测报告与逐题核验](results/step06-a.md) · [正式基线 JSONL](results/step06-a-final.jsonl)

在项目根目录用 PowerShell 执行。先按[启动说明](../../README.md)导入上述固定提交，确认仓库和文档索引已就绪，替换示例仓库 ID。运行时会向已配置的外部模型发送问题和检索片段，可能产生费用。

```powershell
$repoId = "b22a567c-50fe-43f4-a34d-4465e38ae969"
New-Item -ItemType Directory -Force -Path ./evals/repository/results | Out-Null
docker compose run --rm --no-deps -T -v "${PWD}/evals:/app/evals:ro" -v "${PWD}/evals/repository/results:/results" worker python -m evals.repository.run $repoId --output /results/step06-a-local.jsonl
```

脚本只读取 `dev.jsonl` 的开发题。默认 A 组通过 `run_research` 执行单 Agent 初查，每题最多 6 次工具调用、7 次模型调用。运行时只传入 `question` 和固定快照，不入队，不创建任务记录。默认并发 2 题，可用 `--workers 1` 到 `--workers 3` 调整。

- **续跑**　结果按完成顺序逐行写入主机的 `evals/repository/results/step06-a-local.jsonl`。中断后用原命令续跑，只处理尚未写入的题。进行中的请求可能已经计费。配置变更、题号重复或记录截断时停止追加。更换模型服务、索引或实验条件时请换新文件。
- **核对条件**　`config` 记录组别、真实运行标记 `live`、固定快照、模型、工具白名单、每题预算和并发数。`revision` 是开发题、评测入口、`src` 下 Python 源码和去除账号及查询参数的服务地址的摘要。预设模型响应或模拟工具故障的测试单独记录，不计入 A 组。
- **人工判分**　用 `id` 对照开发题，核验 `answer` 和 `sources`，再看 `open_questions`、`required_inputs` 及 `stop_reason`。按上方三项规则判定，`COMPLETED` 仅表示调查已结束。失败题标记为 `FAILED`，仅记录异常类型，续跑时也跳过。存在失败题时程序退出码为 1。
- **成本**　`usage` 的 `tool_requests` 是工具请求数，`tool_executions` 是实际执行数，`tool_attempts` 包含重试。另记模型调用数、可获得的 Token 和单题耗时。缺失用量以 `null` 保留。工具摘要见 `steps`，不保存原始参数、原文或错误正文。

## Step 10–12 · 条件复核功能验证

[查看实测记录与核对结果](results/step10-12.md)

沿用上面的仓库 ID 和服务配置，指定 `--group C` 后调用与任务 API 相同的 `run_workflow`。以下命令只验证六道开发题。

```powershell
docker compose run --rm --no-deps -T -v "${PWD}/evals:/app/evals:ro" -v "${PWD}/evals/repository/results:/results" worker python -m evals.repository.run $repoId --group C --ids code_3 code_2 cross_3 docs_3 unknown_1 unknown_3 --output /results/step10-12-local.jsonl
```

- `--ids` 仅接受不重复的开发题号，省略时运行全部 12 题。不同组别或题目集合要使用不同文件。
- 初查、复核和定向补查分别最多执行 6、2、2 次工具操作。加上各阶段收尾和独立路由，单题最多调用模型 14 次。
- `collaboration` 记录实际走过的阶段、路由和复核意见。将相同阶段的 `stage` 和 `call_id` 配对，可由 `sources` 找到对应的 `steps`。逐题核对直接返回是否合理、复核有无引入错误、补查是否取得新依据。

## 外部搜索边界

A 组和 C 组评测均显式关闭联网搜索，固定使用六个仓库工具，不受部署开关影响。日常调查的联网配置和单次验证方法见 [MCP 公开网页搜索](../../src/mcp_server/README.md#公开网页搜索)。
