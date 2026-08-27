# 中国机动车保险语料与评测规范

## 目标

RAGForge 的首个质量评测域固定为：中国大陆机动车保险（机动车交强险、机动车商业保险、摩托车/拖拉机保险及驾乘人员保障）。保险只是产品边界，检索问题必须围绕投保、保障责任、责任免除、事故报案、理赔、赔偿计算、争议处理和消费者服务展开。

`data/official_sources.json` 保留为泛金融权威来源压力库；它不再作为机动车保险问答质量的主语料，也不能用文档数量推导车险准确率。

## 语料分层

| 层级 | 内容 | 建议规模 | 是否进入质量评测 |
| --- | --- | ---: | --- |
| Core | 中保协示范条款、交强险条例/条款、官方配套释义 | 10-20 | 是，主 Gold Corpus |
| Regulation | 保险法、交强险监管规定、金融监管局车险通知、消费者保护规则 | 20-40 | 是，跨文档问题 |
| Product | 保险公司正式机动车产品条款、投保须知、免责说明 | 60-120 | 是，版本/公司泛化 |
| Service | 保险公司或监管机构正式理赔指南、报案说明、FAQ | 30-60 | 是，流程问题 |
| Hard negative | 同主题但不同险种、旧版本、摩托车/特种车、非车险材料 | 30-60 | 只用于误召回评测 |

首个可交付版本建议 120-180 份，而不是凑满 500 份。每份文件必须是发布方原文；转载、营销软文、模型生成文本和无法确认版本的网页不得入库。

## 来源优先级

1. 国家法律法规和国务院/金融监管部门正式发布的现行文件。
2. 中国保险行业协会正式发布的机动车保险示范条款。
3. 保险公司官网或官方电子保单系统发布的机动车产品条款及投保须知。
4. 监管部门、行业协会、保险公司正式服务页面。

公司产品必须记录 `insurer`、`product_code`、`effective_date`、`expiry_date`（如有）和 `version_label`。征求意见稿、废止文件和历史版本保留为 hard negative 或时效性测试，不得与现行文件混在 active corpus。

## 统一元数据

```json
{
  "domain": "motor_insurance_cn",
  "jurisdiction": "CN",
  "language": "zh-CN",
  "source_class": "public_model_clause|regulation|insurer_product_clause|service_guidance|hard_negative",
  "insurance_type": "compulsory|commercial|motorcycle|special_vehicle|occupant_accident",
  "topic": "coverage|exclusion|claim|settlement|premium|duty|dispute|consumer_service",
  "publisher": "发布机构",
  "published_at": "YYYY-MM-DD",
  "effective_at": "YYYY-MM-DD",
  "status": "effective|historical|draft",
  "source_url": "发布方下载地址",
  "landing_page": "发布方落地页",
  "raw_sha256": "下载后计算"
}
```

## Benchmark 设计

正式 benchmark 使用当前 v2 anchor schema，建议 120 条：

- 40 条条款事实：保障范围、免责、定义、免赔率、赔偿比例。
- 25 条理赔流程：报案时限、材料、查勘、定损、赔款支付和拒赔说明。
- 20 条跨来源问题：示范条款与法律/监管规则共同约束。
- 15 条产品泛化问题：同义表达、不同保险公司条款和版本。
- 10 条时间问题：现行/历史/征求意见稿区分。
- 10 条无答案问题：语料中不存在足够依据，必须拒答。

每条样本至少包含：`query`、`answerable`、`reference_answer`、`key_facts`、`category`、`anchors`、`review.reviewer`、`review.reviewed_at`。可回答样本的 anchor 必须包含 `document_id`、页码或 heading 以及原文 `contains`；无答案样本的 `anchors` 必须为空。

质量门槛：可回答样本 Recall@5 >= 0.90、MRR >= 0.75；无答案问题的空证据识别率单独统计；所有指标必须按 `source_class`、`insurance_type`、`category` 和 `status` 分组报告。

## 数据切分与运行规则

- 按文档切分 train/dev/test，禁止同一条款不同页跨集合泄漏。
- 产品条款按保险公司切分，至少保留一家未出现在开发集中的公司作为泛化测试。
- active corpus 只加载 `status=effective`；历史和 draft 通过显式过滤参数进入时效性测试。
- 评测报告必须保存 manifest 版本、下载报告、SHA-256、chunk 参数、embedding、reranker、candidate_k 和 top_k。
- `official_500` 继续用于吞吐、批量入库和多语言干扰压力测试；机动车保险质量结论只能来自本规范对应的数据集。

## 推荐目录

```text
data/
  motor_insurance/
    manifest.json
    raw/
    download_report.json
    benchmark_v1.json
    exclusions.json
  processed/
    motor_insurance_corpus_summary.json
    motor_insurance_evaluation.json
```
