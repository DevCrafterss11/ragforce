# RAGForge 设计说明

## 1. 目标与非目标

目标是构建企业知识场景的可评测证据检索与索引基础设施，首个质量评测域固定为中国机动车保险：文档更新后引用仍能定位；每种检索、索引、chunk 和 rerank 策略都能在同一测试集上比较；最终回答只能引用实际检索到的证据。泛金融 500 份来源仅保留为压力测试库，不再作为机动车保险质量结论的依据。具体来源分层、元数据、切分和 benchmark 规范见 `docs/motor_insurance_dataset.md`。

当前非目标：多 Agent、Kafka、Redis/Celery、复杂权限中心、公网演示、真实企业规模 OCR 集群和自动微调。它们不会提高当前校招/实习项目的核心证明力。

## 2. 数据模型

```text
documents(id, title, source_uri, active_version_id, created_at)
document_versions(id, document_id, version_no, checksum, metadata, created_at)
chunks(id, version_id, ordinal, page, heading, start_char, end_char, text, metadata)
benchmark_queries(id, dataset, query, created_at)
gold_evidences(query_id, chunk_id, relevance)
evaluation_runs(id, dataset, config, metrics, latency_ms, created_at)
```

其中 `chunk_id` 永不复用；新版本产生新的 `document_version` 与 Chunk。因此任何回答都可显示：`文档名 · v2 · 第 3 页 · 字符 120-480`。官方中文语料的 `document_versions.metadata` 额外保存 `source_url`、`landing_page`、`publisher`、`published_at`、`downloaded_at`、`raw_sha256`、`source_class` 与 `content_origin`；缺任何字段的来源不能走官方语料导入路径。

Benchmark 文件不与运行时 chunk ID 强绑定。v2 正式样本保存 `document_id + page/heading + contains` 稳定锚点、参考答案、关键事实、问题类别和人工审核记录；运行时再解析为当前 active chunk ID。LLM 生成的未审核候选与正式 benchmark 物理分离。

## 3. 检索实验矩阵

| 阶段 | MVP 实现 | 生产替换 |
| --- | --- | --- |
| 关键词召回 | 内存 BM25 | 根据规模评测决定是否迁移至 PostgreSQL/Elasticsearch |
| 向量召回 | 本地 BGE；query/passages 编码分离；Hash 仅用于测试 | 先比较中文/多语模型，再依实测决定 Milvus/pgvector |
| ANN | 默认 brute-force；可选 hnswlib HNSW | 以 Recall/Latency 曲线决定 efSearch、M、候选池 |
| 融合 | RRF / 归一化加权分数 | 同上 |
| 重排 | 本地 bge-reranker / Cross-Encoder；词法重排仅用于测试 | 压缩候选池并按 P95 目标验收 |
| 元数据 | SQLite | benchmark 证明瓶颈后再迁移 PostgreSQL |

实验必须在相同 `query -> gold_chunk_ids` 集上运行，并保存 chunk、embedding、融合与 rerank 配置；不要只记录最终分数。

BGE instruction 必须作为显式实验变量记录：`query_only` 是默认生产策略；`both` 只用于复现历史错误 baseline；`none` 用于消融。passage/document embedding 不应默认拼接 query retrieval instruction。

`chunks.metadata.content_hash` 与 `embedding_cache(embedding_model, content_hash, vector)` 构成增量 embedding 的最小契约。后续做文档 diff、parent-child chunk 或 index atomic swap 时，应复用这个 fingerprint，而不是把“文档版本”误当作“索引版本”。

## 4. RAG 的回答边界

`/ask` 先执行检索，再把 top evidence 以引用锚点返回。默认摘要器不会编造文档外事实。接入 LLM 时必须：

1. 明确要求答案只基于 evidence；
2. 要求每一段答案带 evidence id；
3. 服务端校验引用 id 属于本次检索结果；
4. 证据不足时返回“未找到足够依据”，而不是猜测。

## 5. 后续演进顺序

1. 维护已实现的 500 份权威金融保险来源清单、下载报告、SHA-256 校验和排除台账；以其中保险监管与示范条款来源构建人工审核的中文保险 benchmark，不能把金融来源规模外推为保险问答质量；
2. 通过“自动生成候选 + 逐条人工批准”构建 80–100 条正式 benchmark，其中 15%–20% 为无答案问题；
3. 比较 BM25、中文/多语 embedding、BGE instruction mode、RRF 与 Cross-Encoder，记录分类质量指标与 P50/P95/P99；
4. 跑 candidate_k=10/20/30/50/100 与 HNSW efSearch=16/32/64/128 的质量-延迟曲线；
5. 完善数据库任务状态机；只在评测证明瓶颈后引入 Milvus/OpenSearch/Kafka。
