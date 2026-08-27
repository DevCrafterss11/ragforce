# RAGForge

RAGForge 是一个面向企业知识场景的 Evidence Retrieval & Indexing Infrastructure，本地覆盖多格式知识摄取、结构化 chunk、Sparse/Dense Hybrid Retrieval、可选 ANN、Cross-Encoder 重排、增量 embedding 缓存、版本化 evidence 与可复现评测。中国机动车保险不是项目本体，而是首个公开、可审计、可复现的真实评测语料域。机动车保险语料规范见 [`docs/motor_insurance_dataset.md`](docs/motor_insurance_dataset.md)，正式数据集与泛金融压力库分开管理。

> 项目目标：从真实 bad case 出发，系统优化企业 RAG retrieval pipeline，让保险条款、理赔指南和金融业务资料变成“可检索、可追溯、可评测、可调参”的证据索引。本项目不用预填的演示数字冒充生产指标，所有已宣称数据都可从 SQLite 或 JSON 报告复核。

## 目录

- [当前真实状态](#当前真实状态2026-08-01)
- [系统架构与处理链路](#系统架构与处理链路)
- [已实现的能力](#已实现的能力)
- [快速启动](#快速启动)
- [前端运行界面](#前端运行界面)
- [前端截图与快速操作](#前端截图与快速操作)
- [API 与后台任务](#api-与后台任务)
- [可用的演示问题](#可用的演示问题)
- [中文权威语料、评测与延迟](#中文权威金融保险语料采集与入库)
- [已确认的未实现边界](#已确认的未实现边界)

## 当前真实状态（2026-08-04）

RAGForge 的正式定位是“企业知识检索与证据索引基础设施”，保险是首个中文落地评测域。正式语料只接受国家金融监督管理总局、中国保险行业协会、中国人民银行、公开示范条款和保险公司正式产品条款等发布方原始材料；每份材料必须保存来源 URL、官方落地页、发布日期、下载时间、SHA-256 和发布机构。模型生成内容、二次转载和缺少溯源字段的文件会被采集器拒绝。

受版本控制的权威来源清单现有 500 份：国家金融监督管理总局 70 份、中国保险行业协会 30 份、中国人民银行 100 份、中国证券监督管理委员会 300 份。前两类组成保险首个场景的规则与示范条款基础；人民银行与证监会资料覆盖货币、支付、征信、反洗钱、金融稳定和资本市场监管等可验证知识。2026-08-04 的本地完整同步结果为 500 个文档、4,866 个有效分块和 500 条下载证明记录。清单规模不等于问答准确率，也不等于全金融行业完成评测；运行后的实际数值仍应以 `/stats`、SQLite 和下载报告为准。

仓库保留一个历史性能压力库：3 份中文 PDF 加 497 份英文 NAIC 公共网页，共 5,574 个 active chunks。它用于验证批量采集、断点恢复和多语言干扰下的性能，不作为中文保险问答质量结论。对应的旧摘要见 [`real_corpus_summary.json`](data/processed/real_corpus_summary.json)。原始第三方材料、SQLite 数据库和模型权重不会提交到 Git。

## 系统架构与处理链路

```text
文档/音视频
    │
    ├─ PDF / Office / HTML / 字幕 / Whisper / OCR / DeepDoc（可选）
    │
    ├─ 按页、幻灯片、表格、视频时间切分，写入 SQLite
    │
    ├─ BM25 关键词检索 ─┐
    │                       ├─ RRF/分数融合 ─ Cross-Encoder 重排
    └─ BGE 语义向量检索 ────┘
                                  │
                           Top3 可追溯证据
                                  │
                       glm-5-turbo / 抽取式回答
                                  │
              完整引用校验 → 答案 + 原文 + 页码/时间戳
```

一次问答不会只返回一段模型文字。服务端同时返回证据片段、文档标题、版本、页码或时间戳、`evidence_id`、融合分和重排分。如果 LLM 没有按规则生成完整引用，系统不会展示无来源答案，而是自动降级为带真实引用的原文证据。

## 已实现的能力

- 文档解析：TXT、Markdown、HTML、PDF、DOCX、PPTX、XLSX/XLSM/XLS、SRT/VTT；PDF/PPT 保留页码，Word/Excel/PDF 表格存为 `table_html` 元数据，字幕证据保留 `00:02:10` 级时间锚点。
- 音视频解析：MP4、MOV、MKV、AVI、WebM、MP3、M4A、WAV、FLAC 通过本地 faster-whisper 转写，每个片段保留开始与结束时间，供答案引用。
- 复杂 PDF：可选 RAGFlow DeepDoc（布局、OCR、TSR 与表格旋转校正）或原生解析；`--enable-ocr` 时，仅对嵌入文本不足的页调用本地 PaddleOCR PP-StructureV3。两者均在本机运行，不会将保单或发票发送到远程解析服务。
- 检索：BM25 与 BGE 向量并行召回，RRF/加权融合，候选池默认 100 条，随后以 `BAAI/bge-reranker-base` Cross-Encoder 重排。BGE 默认使用 query-only instruction；可通过 `RAGFORGE_BGE_INSTRUCTION_MODE=query_only|both|none` 做 query/passage 编码消融实验。
- 向量索引：默认本地 brute-force 精确扫描，便于小库可复现；安装 `.[ann]` 并设置 `RAGFORGE_VECTOR_INDEX=hnsw` 后可用 hnswlib 跑 HNSW `efSearch` 的 recall/latency 曲线。
- 增量索引基础：chunk metadata 保存 `content_hash`，SQLite `embedding_cache` 按 `embedding_model + content_hash` 复用 passage vectors；文档小改时未变化 chunk 不再重复 embedding。
- 回答：支持 OpenAI Chat Completions 与 Anthropic Messages 协议；系统指令与不可信证据分离。后端只让 LLM 使用 `[E1]`、`[E2]` 等内部短编号，校验后转换为正文中的 `[1]`、`[2]`，并由右侧证据链提供真实文档、页码和 `evidence_id`；首次漏引会自动修复一次，伪造或越界编号不会被采信，两次失败才降级为带真实引用的原文证据。
- 文件管理：上传原件持久保存在 `data/uploads/`，同名资料自动形成版本、相同内容按 SHA-256 去重；支持原件下载、页码/时间点预览、重新解析和完整删除。
- 后台任务：上传任务持久化到 SQLite，服务重启后会恢复中断队列；同一文档解析期间禁止重复处理或删除。前端可并行提交批量文件，服务端默认最多并行 2 个解析任务、2 个问答请求，单文件上限 100 MB。
- 评测：计算 Recall@K、Precision@K、MRR、nDCG@K、平均/P50/P95/P99 检索延迟与延迟样本数，并将配置和结果写入 SQLite。

Hash embedding 和词法 reranker 只保留给离线单元测试或资源受限诊断，名称中明确标记为 fallback，不能作为语义检索效果对外报告。

## 快速启动

运行环境建议使用 Python 3.12、Node.js 22+ 和 8GB 以上内存。如果启用 Cross-Encoder、Whisper 或 OCR，首次模型下载需要网络，CPU 模式下的精确检索也会明显慢于快速模式。

### 1. 安装后端

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[documents,retrieval,media,dev]'
# 需要扫描件 OCR 时：
.venv/bin/python -m pip install -e '.[ocr]'
```

首次使用 BGE 和 Cross-Encoder 会下载模型至 `data/models/`。可设置 `RAGFORGE_MODEL_CACHE` 改变缓存位置。Cross-Encoder 权重较大，生产部署应在镜像构建阶段预热模型。

### 2. 配置 LLM

复制模板后填入自己的密钥：

```bash
cp .env.example .env
chmod 600 .env
```

本地已验收的配置是智谱 Anthropic Messages 兼容接口与 `glm-5-turbo`。不配置 LLM 时后端仍可运行，但会直接返回抽取式证据而不是生成式答案。

### 3. 导入资料与启动后端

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
export RAGFORGE_DB=data/ragforge_financial_insurance_zh.db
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

### 4. 启动前端

```bash
cd frontend
cp .env.example .env.local
npm install
npm run dev
```

浏览器打开 `http://localhost:3000`，后端 Swagger 文档位于 `http://127.0.0.1:8090/docs`。

### 5. Docker 一体化启动

```bash
docker compose up --build
```

一体化方式同样使用 `http://localhost:3000` 和 `http://127.0.0.1:8090`，并把 `data/` 挂载到宿主机以持久化知识库。

## 项目目录

| 路径 | 作用 |
|---|---|
| `src/ragforge/api.py` | FastAPI 路由、异步任务、文件上传和并发保护 |
| `src/ragforge/parsers.py` | PDF、Office、HTML、字幕、音视频和 OCR 解析 |
| `src/ragforge/retrieval.py` | BM25、向量相似度、RRF 与评分融合 |
| `src/ragforge/engines.py` | BGE embedding、Cross-Encoder 和 LLM 协议适配 |
| `src/ragforge/service.py` | 入库、检索、回答、引用校验与评测主流程 |
| `src/ragforge/repository.py` | SQLite 文档版本、chunks、任务和评测记录 |
| `frontend/` | Next.js/vinext 操作台 |
| `scripts/` | 真实语料构建、人机协同 benchmark、官方评测、HTTP 压测和端到端冒烟 |
| `data/benchmarks/` | 可提交的人工标注小测试集 |
| `data/processed/*.json` | 真实运行产生的聚合报告 |
| `tests/` | 格式解析、引用安全、任务恢复、API 与真实模型测试 |

## 前端运行界面

`frontend/` 是与 FastAPI 直接对接的保险知识操作台。界面不使用预填的模拟统计；左下角文档数、活跃片段数、知识库列表和评测卡片均来自当前后端数据库。

## 前端截图与快速操作

截图使用的是历史性能压力库快照，不能代表当前中文车险语料规模。当前正式车险库位于 `data/motor_insurance/cn_motor_insurance`，包含 160 个源文件，其中 146 个文档成功解析、6048 个 active chunks 已使用真实 BGE 向量入库。画面中的计数、模型状态、检索结果和评测指标均由运行中的 API 返回，不是静态演示数据。

### 首页与连接状态

![RAGForge 智能问答首页：API 已连接、模型状态和实时知识库统计](docs/images/frontend-chat.png)

右上角显示 API 连接状态，左下角显示当前数据库的文档与活跃片段计数；未配置 LLM 时，状态标签会明确显示“抽取式模式”。

### 文档导入

![RAGForge 文档导入：格式、解析器、OCR、切分参数和待处理队列](docs/images/frontend-upload.png)

选择或拖放文件后，先检查 PDF 解析器、OCR 和切分参数，再点击“开始解析入库”。队列会依次显示“待处理、上传中、后台解析中、已入库、失败”；只有后台任务完成后，知识库计数才会更新。

### 回答与证据链

![RAGForge 引用式回答：引用校验、原文证据、页码和检索分数](docs/images/frontend-answer-evidence.png)

模型只负责在自然语言答案中选择 `[E1]`、`[E2]` 等内部证据编号；后端校验后将其显示为简洁的 `[1]`、`[2]`，与右侧同序号证据对应，避免要求模型复制数据库标识。证据链保留文档、版本、页码、`evidence_id`、融合分和重排分；两次引用校验失败时才切换为 `extractive-fallback`。

### 真实评测数据

![RAGForge 评测页：文档、片段及 Recall、MRR、nDCG 和延迟](docs/images/frontend-metrics.png)

评测页读取已经落库的运行结果，并展示数据集、策略、Top K、候选池、重排开关、质量指标和延迟分位数。当前正式车险评测集为 55 条人工审核样本；`official_motor_claims_v2_bge_top5_experiments.json` 保存了真实 BGE `Recall@5` 结果。

首次使用可按下面的顺序操作：

1. 按[快速启动](#快速启动)启动 FastAPI 和前端，在浏览器打开 `http://localhost:3000`。
2. 确认右上角显示“API 已连接”。若显示未连接，点击该状态并填写后端地址；本地默认是 `http://127.0.0.1:8090`。
3. 从左侧“文档导入”上传资料，等待每个任务变为“已入库”；随后可在“知识库”查看文档、版本和活跃片段数。
4. 返回“智能问答”，输入具体问题；日常查询使用“快速模式”，需要更精细排序时取消“快速模式”以启用重排。
5. 提交后在答案卡核对引用校验状态，并在右侧“证据链”展开原文、页码或视频时间锚点。需要比较检索效果时，进入“评测指标”查看已落库的真实评测结果。

> 线上部署时，请在右上角填入可公开访问的 HTTPS 后端地址，或通过 `NEXT_PUBLIC_RAGFORGE_API` 在构建时配置；浏览器无法从公开网站直接访问访问者电脑上的 `127.0.0.1`。

### 整体布局

- 左侧固定导航栏：展示 RAGForge 标识、四个工作区、当前文档数和活跃知识片段数。
- 顶部工作区：显示当前页面名称、API 连接状态与“导入资料”快捷入口。
- API 连接设置：点击“API 已连接/API 未连接”可修改后端地址。本地默认为 `http://127.0.0.1:8090`，公网前端必须配置 HTTPS 后端。
- 连接状态：页面通过 `/health` 区分正在检测、已连接和未连接；未连接时会给出后端启动提示。

### 1. 智能问答

这是默认首页，用于向当前知识库提问并检查证据。

1. 在输入框中填写具体的保险问题。
2. 选择“快速模式”或“精确模式 · 重排”。
3. 点击“检索并回答”，界面在请求期间显示骨架屏。
4. 左侧回答卡显示引用校验状态、模型名称、实际总延迟和回答正文。
5. 右侧“证据链”按相关度列出证据，默认展开第一条。

| 模式 | 处理方式 | 适合场景 | 当前实测特点 |
|---|---|---|---|
| 快速模式 | BM25 + BGE + RRF，不运行 Cross-Encoder | 日常查条款、快速演示 | HTTP 检索 P95 约 397.5 ms |
| 精确模式 | 混合召回后对候选集运行 Cross-Encoder | 长问题、同义表达、需要更好排序时 | 当前 CPU 实测 P95 约 4.737 s |

每条证据可展开查看：

- 原文片段与文档标题。
- PDF/PPT 页码，或视频/字幕的开始时间。
- 表格 HTML 沙箱预览，避免不可信 HTML 执行脚本。
- 可打开的原始文件链接。
- `evidence_id`、融合分和重排分。

“✓ 已通过引用校验”表示答案中的事实段落引用了实际 Top3 证据编号，且正文序号能够映射到右侧真实证据。短标题和“具体如下：”之类的结构性引导语不强制引用；事实段落漏引时会自动请求一次格式修复，仍然漏引或使用越界编号才改为 `extractive-fallback`。模型永远不负责生成真实 `evidence_id`。

### 2. 知识库

知识库页是文档管理界面，顶部三张卡片分别展示文档总数、版本数和当前活跃 chunks。下方表格包含：

- 资料名称与来源 URI。
- 文件格式、当前版本、知识片段数和入库时间。
- “原件”：在新窗口下载或预览上传文件。
- “重解析”：使用保留的原件生成新版本。
- “删除”：删除文档、版本、chunks 和受管理的上传原件。
- “刷新数据”：重新读取文档、统计和评测记录。

同名文档再次上传会形成新版本；原始字节 SHA-256 相同时会去重。文档正在后台解析时，删除和重处理会返回冲突而不是破坏中间状态。

### 3. 文档导入

导入页支持点击选择或拖放多个文件，前端并行提交上传，后端使用受限工作线程处理。界面会逐个显示“待处理、上传中、后台解析中、已入库、失败”状态。

可配置项包括：

- PDF 解析器：Native 始终可选；只有后端安装 DeepDoc 时才会开放 DeepDoc。
- 扫描件 OCR：后端能力检测通过时可开启 PaddleOCR。
- 切分策略：当前前端默认 500 字符、80 字符重叠。
- 格式：PDF、Word、PPT、Excel、HTML/TXT/Markdown、音视频和 SRT/VTT 字幕。
- 上限：默认单文件 100MB，可通过 `RAGFORGE_MAX_UPLOAD_MB` 调整。

上传成功只表示服务端已接收原件；前端会继续轮询持久化 `job_id`，只有状态为 `done` 才显示“已入库”。服务重启后未完成任务会重新进入队列。

### 4. 评测指标

评测页专门区分“目标值”和“已运行数据”。它展示：

- 当前数据库文档数、活跃 chunks 和已落库评测次数。
- 最近一次评测的数据集名称、策略、Top K、候选数与重排开关。
- Recall@K、Precision@K、MRR、nDCG@K 与平均/P50/P95/P99 延迟。
- 最近评测历史，方便比较检索策略和是否重排。

没有运行评测时，页面显示空状态，不会把 94%、`<2s` 等项目目标填成实测结果。

### 前端操作建议

1. 首先确认右上角显示“API 已连接”。
2. 进入“知识库”确认文档数和 chunks 不为零。
3. 先用快速模式测试具体条款问题，再用精确模式比较排序。
4. 展开证据链，核对答案与原文、页码和引用 ID。
5. 上传新资料后等待“已入库”，再返回问答页提问。

公开托管的前端无法直接请求访问者电脑上的 HTTP 本地端口。线上使用时必须单独部署 FastAPI 后端，并通过 `NEXT_PUBLIC_RAGFORGE_API` 或界面右上角配置 HTTPS 地址。Docker Compose 与分离托管说明见 [DEPLOYMENT.md](DEPLOYMENT.md)。

## API 与后台任务

| 方法 | 路径 | 用途 |
|---|---|---|
| `GET` | `/health` | 连接健康检查 |
| `GET` | `/ready` | 检查 SQLite 是否可连接，不消耗 LLM 调用 |
| `GET` | `/metrics` | 返回单进程路由请求数和 P50/P95/P99 |
| `GET` | `/capabilities` | 查询 OCR、DeepDoc、音视频、LLM 和支持格式 |
| `POST` | `/documents/upload` | multipart 上传原件，返回持久化 `job_id` |
| `GET` | `/jobs/{job_id}` | 轮询解析任务状态 |
| `GET` | `/documents` | 列出当前活跃文档与版本 |
| `GET` | `/documents/{id}/download` | 下载或预览原件 |
| `POST` | `/documents/{id}/reprocess` | 从保留原件生成新版本 |
| `DELETE` | `/documents/{id}` | 删除文档、版本、chunks 和受管理原件 |
| `POST` | `/search` | 执行 BM25/向量/混合检索 |
| `POST` | `/ask` | 检索、生成回答并校验引用 |
| `GET` | `/stats` | 返回实时文档、版本、chunk 和评测计数 |
| `POST` | `/benchmarks/evaluate` | 运行人工标注检索评测 |
| `GET` | `/evaluations` | 读取最近评测历史 |

上传、重解析等慢操作不会阻塞 HTTP 请求。任务先以 `queued` 写入 SQLite，工作线程原子领取后变为 `processing`，最终写入 `done` 或 `error`。服务重启会将中断的 `processing` 任务恢复为队列状态。

每个 HTTP 响应都带服务端生成的 `X-Request-ID`，请求日志使用 JSON 输出方法、路由模板、状态码和墙钟耗时，不记录请求体或密钥。`/search` 额外返回 corpus、BM25、query embedding、向量计分、融合、重排和结果构建耗时；`/ask` 返回检索、生成和引用修复耗时。`/metrics` 仅用于本地单进程诊断，服务重启后清零，不冒充多实例监控系统。

上传→后台入库→真实 LLM 引用问答→原件下载→重新解析→删除的 HTTP 冒烟报告见 [`e2e_smoke.json`](data/processed/e2e_smoke.json)；报告由脚本运行时直接写入，不是手工填造。

## 可用的演示问题

当前中文种子知识库包含机动车、特种车、摩托车和拖拉机商业保险示范条款。可以使用以下问题检查实际问答效果：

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

## 中文权威金融保险语料：采集与入库

[`data/official_sources.json`](data/official_sources.json) 是受版本控制的 500 份来源清单，而不是模型生成的语料。每条必须是发布方原始文件，并包含 `url`、`landing_page`、`published_at`、`publisher`、`source_class`、`language`、`jurisdiction` 和 `content_origin`。构建器只从官方目录读取 URL、标题和发布日期；下载阶段再记录最终 URL、下载时间、Content-Type 和 SHA-256。任何访问受限、空解析或不满足字段约束的资料都不会进入 SQLite，必要时须记录到排除台账后由后续来源替换。

| 发布方 | 份数 | 主要内容 |
| --- | ---: | --- |
| 国家金融监督管理总局 | 70 | 银行保险监管规则、公告与统计 |
| 中国保险行业协会 | 30 | 示范条款、行业自律与服务规范 |
| 中国人民银行 | 100 | 货币、支付、征信、反洗钱与金融稳定 |
| 中国证券监督管理委员会 | 300 | 资本市场规则、监管措施与投资者保护 |

```bash
# 一次性同步全部来源；报告不会将第三方原文提交到 Git。
.venv/bin/python scripts/build_real_corpus.py \
  --database data/ragforge_financial_insurance_zh.db \
  --enforce-source-target --minimum-source-count 500

# 也可按 100 份一批断点续跑；已入库的稳定 document id 会自动跳过。
.venv/bin/python scripts/build_real_corpus.py \
  --database data/ragforge_financial_insurance_zh.db \
  --enforce-source-target --minimum-source-count 500 \
  --batch-start 0 --batch-size 100
```

每次下载会生成 `data/processed/official_zh_download_report.json`，逐条记录来源 URL、最终下载 URL、发布日期、下载时间、文件大小、SHA-256、Content-Type、ETag 和 Last-Modified。入库前会重新计算 SHA-256；任何文件被替换、下载为错误页面、缺少来源字段或标记为非发布方原始内容都会失败。原始材料和本地报告由 `.gitignore` 排除，避免再分发第三方内容。

## 中国车险评测：真实 BGE 结果

当前正式车险数据库使用 `BAAI/bge-small-zh-v1.5` 生成真实向量，评测集为 55 条人工审核、重新绑定当前数据库锚点的车险问题。配置为 `Top K=5`、候选池 100、brute-force 向量检索，未启用 Cross-Encoder。结果文件为 [`official_motor_claims_v2_bge_top5_experiments.json`](data/benchmarks/official_motor_claims_v2_bge_top5_experiments.json)。

| 检索策略 | Recall@5 | Precision@5 | MRR | nDCG@5 | 平均延迟 |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.5136 | 0.1236 | 0.3988 | 0.4266 | 144.34 ms |
| BGE 向量 | 0.4727 | 0.1091 | 0.3485 | 0.3754 | 140.93 ms |
| BM25 + BGE RRF | 0.4909 | 0.1164 | 0.3785 | 0.4064 | 140.82 ms |

这组结果是检索指标，不是端到端答案准确率；当前 v2 样本全部为可回答问题，尚未覆盖 `unanswerable` 和 `temporal` 拒答/时效性分项。

复现当前车险 `Recall@5` 评测：

```bash
PYTHONPATH=src TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 \
.venv/bin/python scripts/retrieval_experiments.py \
  --database data/motor_insurance/ragforge_motor_insurance_main.db \
  --benchmark data/benchmarks/official_motor_claims_v2_bge.json \
  --top-k 5 --candidate-k 100 \
  --strategies bm25,vector,rrf --rerank-modes false \
  --vector-indexes brute_force --embedding semantic --reranker lexical \
  --output data/benchmarks/official_motor_claims_v2_bge_top5_experiments.json
```

## 历史评测：兼容结果

[`official_motor_claims.json`](data/benchmarks/official_motor_claims.json) 是依据中保协公开条款人工核对的 8 条检索锚点。下表是在历史 500 文档混合语言压力库上运行的检索策略 × 重排消融，完整机器环境、run id 和精确小数位保存在 [`official_evaluation_summary.json`](data/processed/official_evaluation_summary.json)。它不能替代中文核心语料的正式质量报告。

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

### 人机协同 benchmark 工作流

LLM 只生成候选初稿，不能直接写入正式 benchmark。候选文件保存完整原文以便审核，默认写入已被 `.gitignore` 排除的 `data/benchmark_work/`；导出命令只处理带审核人和审核时间的 `approved` 样本。

```bash
# 1. 按机动车保险规范生成 120 条待审核候选，其中 10 条为无答案候选
.venv/bin/python scripts/benchmark_workflow.py generate

# 2. 逐条批准、修改或拒绝；每次操作都会原子 checkpoint
.venv/bin/python scripts/benchmark_workflow.py review --reviewer your-name
.venv/bin/python scripts/benchmark_workflow.py status

# 3. 只导出已经人工批准的样本
.venv/bin/python scripts/benchmark_workflow.py export

# 4. 对正式 v2 benchmark 运行检索消融
.venv/bin/python scripts/run_official_evaluation.py
```

对 BGE 指令、候选池大小和 ANN 参数做独立检索实验时，使用统一矩阵脚本。每条输出都会记录实际 `embedding_model`（含 instruction mode）、重排模型、`candidate_k`、索引类型及墙钟耗时，便于比较质量-延迟，而不是把不同配置的分数混在一起。

```bash
# BGE query/passages instruction 消融；query_only 是生产默认值
.venv/bin/python scripts/retrieval_experiments.py \
  --database data/motor_insurance/ragforge_motor_insurance_main.db \
  --benchmark data/motor_insurance/benchmark_v1.json \
  --bge-instruction-modes query_only,both,none \
  --candidate-k 10,20,30,50,100 \
  --output data/processed/bge_instruction_ablation.json

# 安装 pip install -e '.[ann]' 后，再对 HNSW efSearch 跑 recall/latency 曲线
.venv/bin/python scripts/retrieval_experiments.py \
  --vector-indexes hnsw --hnsw-ef-search 16,32,64,128 \
  --output data/processed/hnsw_ablation.json
```

v2 样本保留 `reference_answer`、`key_facts`、`category`、稳定原文锚点与人工审核记录。无答案样本不声明伪 gold chunk，因此不进入 Recall/MRR 等检索指标分母；其数量会单独记录，供后续拒答评测使用。旧版 8 条锚点格式仍可复现。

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
- 没有 5,000+ 内部文件、94% 答案准确率或真实业务日均查询日志。500 份权威金融保险来源清单不等于中文保险准确率；仍需在人工审核的中文保险 benchmark 上报告检索、引用与拒答指标。

设计细节见 [DESIGN.md](DESIGN.md)。
