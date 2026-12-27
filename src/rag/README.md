# 项目文档索引与检索

在项目根目录执行 `docker compose up -d --build`。API 启动时建立新表，Qdrant 数据保存在
`qdrant_data` 卷中，默认不向宿主机开放端口。

**从 v2 升级**　当前格式为 `markdown-v3-cl100k_base`。用同一版本的代码重建并启动 API、Worker
和 MCP 服务。API 初始化时会为旧表补充 `body`、`layout` 两列，保留已有记录。
每个要使用的旧快照需按下方「构建和检查」重新提交一次索引，无需强制重建或删除数据卷。
查询旧格式会返回 `REINDEX_REQUIRED`。构建时可复用输入和模型版本一致的向量。

## 配置

- `RAG_AUTO_INDEX=true` 是默认值。导入或同步公开仓库成功后，Worker 会把符合条件的 Markdown
  片段、路径和标题发往配置的 Embedding 服务，可能产生费用。设为 `false` 后只允许手动构建。
- `EMBED_BASE_URL` 使用 OpenAI 兼容地址，`EMBED_MODEL_NAME` 默认为 `text-embedding-v4`，
  `EMBED_API_KEY` 仅在请求时读取。每批最多 10 条，向量固定为 1024 维。
- `QDRANT_URL` 默认为 `http://qdrant:6333`。更改环境变量后重建对应容器，保持 API 和 Worker 配置一致。
- 默认检索模式 `auto` 使用外部重排。按 [.env.example](../../.env.example) 设置
  `RERANK_MODEL_NAME`、`RERANK_BASE_URL`、`RERANK_API_KEY`。地址须填写完整的 POST 接口路径，客户端直接使用该地址。
  [百炼文本排序接口](https://help.aliyun.com/zh/model-studio/text-rerank-api)使用工作空间地址
  `https://<WorkspaceId>.cn-beijing.maas.aliyuncs.com/compatible-api/v1/reranks`。
  更换服务时，若同样使用 Bearer 鉴权、相同的请求字段及 `results[].index` 和 `relevance_score` 响应格式，
  只需更新这三项配置。变更重排配置不需要重建索引。

## 查询

```bash
docker compose exec worker python -m scripts.demo_retrieval <repository_id> <commit_sha> "怎样提交一个新任务？"
```

默认自动路由。独立路径和代码符号走关键词，首字母大写的两三个英文词组成的短语也会优先查关键词，
只有唯一候选且完整短语命中才提前返回。其他情况使用混合检索。仅在混合检索有至少两条不同的有效证据时，
将原始问题和前 8 条候选的清洗文本（含标题）发给外部重排服务，可能产生费用。发送前检查仓库、
提交、索引批次、片段标识、摘要和技术名称约束。模型只返回分数，证据正文和引用由本地生成。

BM25 直接读取建库时清洗好的正文，保留跨片段代码中的注释。常规关键词召回为空时，
中英混合问题可以通过任务调度、任务队列、异步任务、消息代理、消息队列五类英文短语补查。
补查要求问题中的英文技术名和已识别的完整概念同时出现在同一个片段内。

查看 `data.route` 了解路由，`data.rerank` 记录重排状态、候选数、估算用量和可用的服务端用量。
重排最多等待 3 秒，受 12 秒总预算约束。超时、缺少配置或响应异常时沿用融合顺序，返回 `partial`
及 `RERANK_TIMEOUT` 或 `RERANK_UNAVAILABLE`。如需直接对比未重排结果，使用 `--mode hybrid`。
仅将 `data.context` 传给生成模型。更多用法见[检索评测记录](../../evals/retrieval/README.md)。

## 上下文压缩与引用

所有模式在校验和排序后执行本地抽取，不额外调用模型。建库时保留原文 `content`、
逐行对齐的清洗正文 `body` 和原始 Markdown 边界 `layout`。被清洗掉的行以空行占位，
组装模型输入时去掉首尾占位行。检索仅核对已召回的入库记录，常规路径不再读取 Git 或重新分块。
需要独立核对原始提交时，显式调用 `read_file`。
优先保留完整示例、对应说明、条件和警告。独立表格可以保留表头与目标行，简单无序列表可以按项抽取。
默认保留 96 Tokens 以内的短片段。预算紧张时也会尝试提取其中的完整证据。
多步骤操作、跨块代码、流程图、局部匹配不明确的跨语言问题会保留原有片段。
仍然放不下时跳过该条并标记 `truncated`，正常抽取和提前结束不会引起 `partial`。

- `matches[].content` 和原始行号保留整个片段。用 `selected_ranges` 中的起止行及 URL 回查抽取的正文。
  每个区间的首尾都计入。标题路径、续表表头等辅助信息仍来自分块前缀。
- `compression` 使用同一批已选证据的完整拼接文本计算压缩前后用量，包括标签和分隔符。
  `saved_tokens` 不包含减少证据条数的收益。计数使用 cl100k_base，与服务端实际计费可能不同。
- `top_k` 是上限。在 auto 模式下，若重排前两名分差至少为 0.4，且实际展示的首条证据已给出
  唯一目标接口的 HTTP 方法或配置赋值，可提前结束。对比、流程、存在互补约束或降级时继续选取。
  `compression.early_stop` 记录是否提前结束。0.4 是初始分差，换模型后应重新校准。

## 同进程缓存

使用以下命令在同一进程重复检索，分别查看两次输出的 `data.cache`、`data.model_calls` 和 `latency_ms`。

```bash
docker compose exec worker python -m scripts.demo_retrieval <repository_id> <commit_sha> "怎样提交一个新任务？" --repeat 2
```

| 缓存 | 最大条数 | 有效期 | 复用范围 |
|---|---:|---:|---|
| embedding | 512 | 30 分钟 | 同仓库、模型版本和实际向量输入，可跨提交 |
| candidates | 256 | 5 分钟 | 同仓库、提交、生效批次、召回配置、模式与问题 |
| rerank | 256 | 10 分钟 | 同仓库、提交、批次、服务地址、模型、原始问题和有序候选文本 |

写入超限时优先淘汰已过期条目，其余按最近使用顺序淘汰。命中不延长有效期。
相同键同时到达时只计算一次，等待者超时不会取消共享任务。
`hit` 表示命中，`miss` 表示首次计算，`shared` 表示等待同一计算，`skipped` 表示跳过该层。
`model_calls` 按本次请求发起的模型调用尝试计数。命中重排缓存时 `total_tokens` 为 0，
`estimated_tokens` 仍表示本批文本的估算大小。

不缓存最终答案或上下文。候选命中后仍读取当前批次的数据库记录，核对片段并按本次预算打包。
空召回和降级排名不写入对应缓存，失效证据会淘汰候选缓存。已成功的查询向量仍可复用。
缓存与合并均限单进程，不同 Celery 子进程、容器或独立 CLI 调用之间不共享。

## 构建和检查

在 [Swagger UI](http://localhost:8000/docs) 的 repositories 分组中，先从版本列表获取完整的 40 位 SHA。
旧仓库无需重新拉取，直接调用以下接口即可。

- `POST /api/v1/repositories/{repository_id}/revisions/{commit_sha}/index` 提交构建。
  默认复用已就绪的同配置索引。请求体 `{"force":true}` 强制重建，仍会复用相同输入的有效向量。
- `GET /api/v1/repositories/{repository_id}/revisions/{commit_sha}/index` 查询最近一次构建。
  `index_id` 表示最新批次，`active_index_id` 表示实际生效批次。未建立过索引时返回 404。

`PENDING` 等待投递或执行，`BUILDING` 正在构建，`READY` 已通过数量校验。
`PARTIAL` 表示部分材料无法读取或切分，已有当前格式的完整索引时保留原索引。`FAILED` 不会发布。
主动排除评测文件和跳过空文件不触发部分失败。无文档可索引时允许 READY 且数量为零。

队列投递失败、模型配置错误或服务不可用时，修复原因后再次提交。
若 Worker 意外中断，连续 30 分钟没有进度后再次 POST 可替换超时任务。
Worker 成功替换生效批次后，延迟 60 秒回收同一仓库、同一提交下过了保护期的旧 READY / PARTIAL 批次。
先确认 Qdrant 删除完成，再移除对应的片段和索引记录。保留其他提交、未完成及失败批次。
清理失败会重试两次，未入队或仍未完成时可由下一次成功替换补清。直接调用 `build_index()`
的独立脚本不投递 Celery 清理任务。

在 Worker 中核对生效索引的文档和向量数量，无需再次请求模型。

```bash
docker compose exec worker python -m scripts.demo_document_index <repository_id> <commit_sha>
```

## 测试

在安装项目依赖的 Python 环境中执行以下命令。默认使用 SQLite、内存向量替身与模拟模型响应。

```bash
python -m unittest discover -s tests -p test_embeddings.py
python -m unittest discover -s tests -p test_document_index.py
python -m unittest tests.test_retriever tests.test_reranker tests.test_rag_keyword tests.test_rag_chunker
python -m unittest tests.test_rag_compressor tests.test_rag_cache
```

仅在隔离测试环境中设置 `TEST_RAG_DATABASE_URL` 和 `QDRANT_URL` 运行真实存储测试。
该模式会建表、写入测试数据并创建独立集合，仍然模拟向量模型。不要指向业务库。
