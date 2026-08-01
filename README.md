# RAGForge

RAGForge 是一个保险知识问答系统的本地可运行实现。它把文档版本、页/页码锚点、表格 HTML、混合检索、Cross-Encoder 重排、引用约束和可复现评测放在同一条证据链上。

## 当前真实状态（2026-08-01）

本仓库已在当前 macOS arm64 机器上实际完成 500 份公开保险资料的采集与入库，不是生成的占位文档：3 份中国保险行业协会 PDF 加 497 份 NAIC 公开 HTML 文章，共产生 5,574 个 active chunks。NAIC 原始页面合计 70,253,287 bytes，SQLite 为 69,718,016 bytes；包括本地 BGE、Cross-Encoder、Whisper 权重在内的整个 `data/` 实际磁盘占用为 1,874,440,192 bytes（1.746 GiB），低于 2 GiB 硬上限。可核验摘要见 [`real_corpus_summary.json`](data/processed/real_corpus_summary.json)。

采集器每份文件完成后原子写 checkpoint，已有文件按字节数与 SHA-256 校验后跳过；`.part` 文件使用 HTTP `Range` 续传；对 429/408/425/5xx 执行 `Retry-After` 优先的指数退避加 jitter；每个域名单独维护下一次允许请求时间。首次真实采集为 497/497 成功、0 失败、0 个 429；随后再次运行实测恢复了 497/497 份且没有重复下载正文。429、断点 Range 和同域节流路径另有自动化测试覆盖，不能把首次采集中“未遇到 429”写成“线上已承受 429”。

## 已实现的能力

- 文档解析：TXT、Markdown、HTML、PDF、DOCX、PPTX、XLSX/XLSM/XLS、SRT/VTT；PDF/PPT 保留页码，Word/Excel/PDF 表格存为 `table_html` 元数据，字幕证据保留 `00:02:10` 级时间锚点。
- 音视频解析：MP4、MOV、MKV、AVI、WebM、MP3、M4A、WAV、FLAC 通过本地 faster-whisper 转写，每个片段保留开始与结束时间，供答案引用。
- 复杂 PDF：可选 RAGFlow DeepDoc（布局、OCR、TSR 与表格旋转校正）或原生解析；`--enable-ocr` 时，仅对嵌入文本不足的页调用本地 PaddleOCR PP-StructureV3。两者均在本机运行，不会将保单或发票发送到远程解析服务。
- 检索：BM25 与 BGE `BAAI/bge-small-zh-v1.5` 向量并行召回，RRF/加权融合，候选池默认 100 条，随后以 `BAAI/bge-reranker-base` Cross-Encoder 重排。
- 回答：支持 OpenAI Chat Completions 与 Anthropic Messages 协议；系统指令与不可信证据分离，配置 LLM 后每段答案必须引用实际发给模型的 Top3 证据之一的完整标记，裸 `evidence_id`、伪造或越界引用均会被拒绝。
- 文件管理：上传原件持久保存在 `data/uploads/`，同名资料自动形成版本、相同内容按 SHA-256 去重；支持原件下载、页码/时间点预览、重新解析和完整删除。
- 后台任务：上传任务持久化到 SQLite，服务重启后会恢复中断队列；同一文档解析期间禁止重复处理或删除。前端可并行提交批量文件，服务端默认最多并行 2 个解析任务、2 个问答请求，单文件上限 100 MB。
- 评测：计算 Recall@K、Precision@K、MRR、nDCG@K、平均/P50/P95/P99 检索延迟与延迟样本数，并将配置和结果写入 SQLite。

Hash embedding 和词法 reranker 只保留给离线单元测试或资源受限诊断，名称中明确标记为 fallback，不能作为语义检索效果对外报告。

## 安装

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[documents,retrieval,media,dev]'
# 需要扫描件 OCR 时：
.venv/bin/python -m pip install -e '.[ocr]'
```

首次使用 BGE 和 Cross-Encoder 会下载模型至 `data/models/`。可设置 `RAGFORGE_MODEL_CACHE` 改变缓存位置。Cross-Encoder 权重较大，生产部署应在镜像构建阶段预热模型。

## 导入与服务

```bash
.venv/bin/ragforge path/to/guide.pdf --database data/ragforge.db --enable-ocr
# 已在本机部署 RAGFlow DeepDoc 时：
.venv/bin/ragforge path/to/contract.pdf --pdf-parser deepdoc --database data/ragforge.db
# 导入目录时，使用 4 个线程并发解析；SQLite 写入和 embedding 保持串行，避免版本竞争：
.venv/bin/ragforge path/to/documents --workers 4 --database data/ragforge.db
.venv/bin/uvicorn ragforge.api:app --reload --port 8090
```

可选环境变量：

```bash
export RAGFORGE_DB=data/ragforge_official_500.db
export RAGFORGE_EMBEDDING_MODEL=BAAI/bge-small-zh-v1.5
export RAGFORGE_RERANK_MODEL=BAAI/bge-reranker-base
export RAGFORGE_LLM_BASE_URL=https://your-compatible-endpoint/v1
export RAGFORGE_LLM_API_KEY=...
export RAGFORGE_LLM_MODEL=...
# Anthropic Messages 协议（例如智谱）：
export RAGFORGE_LLM_PROVIDER=anthropic
export RAGFORGE_ANTHROPIC_BASE_URL=https://open.bigmodel.cn/api/anthropic
export RAGFORGE_ANTHROPIC_API_KEY=...
export RAGFORGE_ANTHROPIC_MODEL=glm-5-turbo
```

也可以将上述三个 LLM 配置写入仓库根目录的 `.env`；服务会自动读取它。真实 `.env` 已被 `.gitignore` 排除，模板见 [`.env.example`](.env.example)，不要把密钥写进前端的 `NEXT_PUBLIC_*` 变量。

`POST /documents/upload` 接收浏览器 multipart 文件并返回后台 `job_id`，`GET /jobs/{job_id}` 查询解析状态；`GET /documents/{id}/download`、`POST /documents/{id}/reprocess`、`DELETE /documents/{id}` 提供原件与版本管理。`POST /documents`、`POST /search`、`POST /ask`、`POST /benchmarks/evaluate` 分别用于文本导入、检索、受引用约束的问答和评测；`GET /documents`、`GET /stats` 与 `GET /evaluations` 为前端提供实时数据。接入 LLM 时，`/ask` 会校验每一个非空答案段落包含本轮检索中的 `evidence_id`，缺失或伪造引用会被拒绝。

上传→后台入库→真实 LLM 引用问答→原件下载→重新解析→删除的 HTTP 冒烟报告见 [`e2e_smoke.json`](data/processed/e2e_smoke.json)；报告由脚本运行时直接写入，不是手工填造。

## 配套前端

`frontend/` 是与上述 API 直接配套的操作台，包含智能问答、证据链展开、文档/音视频拖拽上传、知识库版本列表和真实评测指标四个页面。它默认连接 `http://127.0.0.1:8090`，也可在右上角保存一个 HTTPS API 地址。

```bash
# 终端 1：启动真实 RAG 后端
RAGFORGE_DB=data/ragforge_official_500.db .venv/bin/uvicorn ragforge.api:app --reload --port 8090

# 终端 2：启动前端
cd frontend
cp .env.example .env.local
npm install
npm run dev
```

打开 `http://localhost:3000`。公开托管的前端无法直接请求浏览器所在机器的 HTTP 本地端口，线上使用时请部署 FastAPI 后端并通过 `NEXT_PUBLIC_RAGFORGE_API` 或页面右上角配置 HTTPS 地址。Docker Compose 与分离托管说明见 [DEPLOYMENT.md](DEPLOYMENT.md)。

## 可用的演示问题

当前知识库主要包含机动车、特种车、摩托车和拖拉机商业保险条款，以及部分 NAIC 保险资料。可以使用以下问题检查实际问答效果：

- 发生交通事故后，应该在多长时间内通知保险公司？
- 车险理赔需要提交哪些材料？
- 交通事故证明需要由哪个部门出具？
- 双方自行协商处理事故，需要提供什么材料？
- 车辆被盗抢后应该如何报案？
- 哪些情况下保险公司不负责赔偿？
- 保险期间一般是多久？
- 发生事故后，被保险人有哪些义务？
- 施救费用是否属于赔偿范围？
- 车辆全损时赔偿金额如何计算？
- 特种车商业保险的理赔流程是什么？
- 摩托车或拖拉机发生事故后如何申请理赔？
- 驾驶证或行驶证异常是否影响赔偿？
- 重复保险如何赔付？
- 保险人收到理赔材料后如何处理？

提问时建议写明险种和具体场景，并尽量一次聚焦一个问题。例如可以询问“请列出车险事故理赔所需材料，并标注出处”，或“比较特种车保险和摩托车保险的事故通知要求”。

当前不适合询问实时保费报价、个人保单状态、某次案件的精确赔付金额或保险公司内部处理进度，因为知识库没有接入个人保单和业务系统数据。

## 500 份真实公开语料：采集与入库

[`data/official_sources.json`](data/official_sources.json) 列出中国保险行业协会公开发布的 2020 版机动车、特种车、摩托车/拖拉机商业保险示范条款及原始 URL；NAIC 文档候选来自其公开 sitemap 的 `/article/` 页面。完整运行：

```bash
.venv/bin/python scripts/build_real_corpus.py \
  --target 500 \
  --database data/ragforge_official_500.db \
  --max-disk-gb 2 \
  --reserve-mb 256 \
  --per-domain-seconds 0.20
```

下载报告保存 URL、时间、字节数、正文字符数和 SHA-256；原始材料、完整 500 条报告与模型权重由 `.gitignore` 排除，避免再分发第三方内容。生产使用前仍须核对发布方条款。摘要不包含伪造文档或合成文本。

## 双轴消融：真实结果

[`official_motor_claims.json`](data/benchmarks/official_motor_claims.json) 是依据中保协公开条款人工核对的 8 条检索锚点。在 500 文档/5,574 chunks 数据库上，使用 `BAAI/bge-small-zh-v1.5`、候选池 100、Top K=3，并在两次显式预热后实际运行检索策略 × 重排 3×2 消融。完整机器环境、run id 和精确小数位保存在 [`official_evaluation_summary.json`](data/processed/official_evaluation_summary.json)。

| 召回策略 | Cross-Encoder | Recall@3 | MRR | nDCG@3 | 平均延迟 | 延迟计数 |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 关 | 0.4583 | 0.2500 | 0.2615 | 90.889 ms | 8 |
| BM25 | 开 | 0.5833 | 0.4583 | 0.4245 | 2544.351 ms | 8 |
| BGE 向量 | 关 | 0.0417 | 0.1250 | 0.0587 | 79.521 ms | 8 |
| BGE 向量 | 开 | 0.5833 | 0.4583 | 0.4245 | 2635.764 ms | 8 |
| BM25 + BGE RRF | 关 | 0.2917 | 0.2292 | 0.2000 | 84.933 ms | 8 |
| BM25 + BGE RRF | 开 | 0.5833 | 0.4583 | 0.4245 | 2646.124 ms | 8 |

复现命令：

```bash
.venv/bin/python scripts/run_official_evaluation.py \
  --database data/ragforge_official_500.db \
  --top-k 3 --candidate-k 100
```

这些数字反映一个重要事实：真实重排提高了该小基准的排序指标，但本机 CPU 延迟超过 2 秒；向量单路在加入大量英文干扰文档后也表现很差。8 条查询只够做可复现的 smoke benchmark，不能外推为“94%答案准确率”。

## HTTP 延迟压测与“钳表式”样例

压测脚本请求真实 FastAPI `/search`，以客户端 `perf_counter_ns` 记录逐请求墙钟时间，不读取服务端自报值。2026-08-01 当前修订的实测均使用 Top3、候选 100：无重排组计量 20 次/并发 4/预热 2，重排组计量 10 次/并发 2/预热 1；共 30/30 成功、0 错误。

| 配置 | P50 | P95 | P99 | 吞吐 |
|---|---:|---:|---:|---:|
| 混合 RRF，无重排 | 299.328 ms | 397.547 ms | 404.033 ms | 13.136 req/s |
| 混合 RRF，BGE Cross-Encoder 重排 | 4719.660 ms | 4737.202 ms | 4737.832 ms | 0.424 req/s |

```bash
RAGFORGE_DB=data/ragforge_official_500.db .venv/bin/uvicorn ragforge.api:app --port 8090
.venv/bin/python scripts/benchmark_latency.py --url http://127.0.0.1:8090 \
  --requests 10 --concurrency 2 --warmup 1 --strategy rrf --rerank
```

[`latency_benchmark.json`](data/processed/latency_benchmark.json) 和 [`latency_benchmark_no_rerank.json`](data/processed/latency_benchmark_no_rerank.json) 保留 P50/P95/P99、成功/错误计数以及首 5 条和最慢 5 条“钳表式原始读数”样例。例如重排组首条实测为 4737.989 ms、HTTP 200；这不是推算或模拟数据。

## 已确认的未实现边界

- 当前本机已切换至智谱 Anthropic Messages 接口；密钥只存在于被忽略且权限受限的本地 `.env`，不进入前端、README 或评测报告。2026-08-01 已用 `glm-5-turbo` 完成真实短请求验收，成功返回回答并保留 evidence ID。完整知识库问答延迟仍需通过 HTTP 压测持续记录。
- 没有 200 名真实员工的访问日志，也没有完成 200 用户生产验收；未实现。
- 没有达到或验证 300 QPS。当前最佳实测只是无重排并发 4 时 13.136 req/s；带重排为 0.424 req/s。
- 带 Cross-Encoder 的实测 P95 为 4.737 秒，因此 `<2s` SLA 未实现；无重排虽低于 2 秒，也不能替代完整问答链路 SLA。
- DeepDoc 适配代码存在，但当前环境未安装 DeepDoc，因而没有真实的 73%→91.2% 解析准确率或 8→2.8 秒/页数据；这些指标未实现。
- 没有 5,000+ 内部文件、94% 答案准确率或真实业务日均查询日志。本仓库只声明上面能够由本地报告复核的 500 份公开文档和检索/延迟结果。

设计细节见 [DESIGN.md](DESIGN.md)。
