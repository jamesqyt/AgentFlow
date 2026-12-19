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
- A 为单 Agent，B 启用上下文筛选，C 再启用条件复核。分别记录通过题号、遗漏、工具及模型调用数、可得 Token 和调查耗时。复核净纠错为 B 错 C 对减去 B 对 C 错的题数。
- unknown_1 的两种模拟输入仅用于开发，不额外计入 32 道题。保持问题不变，附加以下任意一行，检查排查顺序是否随证据变化。

| 模拟输入 | 应观察到的变化 |
| --- | --- |
| initial=A resume=A worker_before=P1 worker_after=P2 error=checkpoint_missing | 优先验证进程切换后能否访问原检查点，同时保留其他解释 |
| initial=A resume=B worker_before=P1 worker_after=P2 error=checkpoint_missing | 优先核对标识传递，不能据此断定 A 的检查点已丢失 |

## 外部搜索边界

新增的 web_search 只用于公开资料查询。基线提交不包含这个工具。当前应用通过 `get_tool_by_name("web_search").invoke({"query": "Python pathlib", "max_results": 2})` 可以单独调用。返回 JSON 文本，包含 provider、results、source_type 和 fallback_notes。backend 可选 hybrid、tavily、serpapi，默认按顺序尝试两个已配置的服务。无可用结果时抛出 SearchError。

配置项为 TAVILY_API_KEY 和 SERPAPI_API_KEY，使用 Compose 注入。若把全局 RESEARCH_TOOL 改成 web_search，旧研究节点会把原始问题及上下文拼入查询，因而仅适用于公开输入。仓库诊断应保留独立的只读工具白名单。
