# RAGForge 设计说明

## 1. 目标与非目标

目标是构建一个可验证的企业知识检索系统：文档更新后引用仍能定位；每种检索策略都能在同一测试集上比较；最终回答只能引用实际检索到的证据。

第一版非目标：多 Agent、Kafka、复杂权限中心、真实企业规模 OCR 集群、自动微调。它们不会提高 MVP 的核心证明力。

## 2. 数据模型

```text
documents(id, title, source_uri, active_version_id, created_at)
document_versions(id, document_id, version_no, checksum, metadata, created_at)
chunks(id, version_id, ordinal, page, heading, start_char, end_char, text, metadata)
benchmark_queries(id, dataset, query, created_at)
gold_evidences(query_id, chunk_id, relevance)
evaluation_runs(id, dataset, config, metrics, latency_ms, created_at)
```

其中 `chunk_id` 永不复用；新版本产生新的 `document_version` 与 Chunk。因此任何回答都可显示：`文档名 · v2 · 第 3 页 · 字符 120-480`。

## 3. 检索实验矩阵

| 阶段 | MVP 实现 | 生产替换 |
| --- | --- | --- |
| 关键词召回 | 内存 BM25 | Elasticsearch / OpenSearch 或同等服务 |
| 向量召回 | HashEmbedding | BGE embedding + Milvus |
| 融合 | RRF / 归一化加权分数 | 同上 |
| 重排 | 词元重叠 fallback | bge-reranker / Cross-Encoder |
| 元数据 | SQLite | PostgreSQL + JSONB |

实验必须在相同 `query -> gold_chunk_ids` 集上运行，并保存 chunk、embedding、融合与 rerank 配置；不要只记录最终分数。

## 4. RAG 的回答边界

`/ask` 先执行检索，再把 top evidence 以引用锚点返回。默认摘要器不会编造文档外事实。接入 LLM 时必须：

1. 明确要求答案只基于 evidence；
2. 要求每一段答案带 evidence id；
3. 服务端校验引用 id 属于本次检索结果；
4. 证据不足时返回“未找到足够依据”，而不是猜测。

## 5. 后续演进顺序

1. 完善多格式 parser 和页面/幻灯片/单元格 anchor；
2. 以公开、可再分发语料构建 100+ query 的人工校验 benchmark；
3. 真实 embedding、Milvus 与 Cross-Encoder 对照；
4. 增加 PostgreSQL、文档权限过滤与异步导入；
5. 只有解析耗时或并发量构成真实瓶颈时，再引入消息队列。
