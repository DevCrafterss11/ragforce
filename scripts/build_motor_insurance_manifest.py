#!/usr/bin/env python3
"""Extract the verified motor-insurance subset from the authoritative manifest."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


TERMS = ("保险", "机动车", "交强险", "车险", "新能源汽车", "摩托车", "拖拉机", "驾乘", "交通事故", "车联网", "车辆增值", "车船税", "理赔", "承保", "投保")
EXCLUDED = ("银行", "人寿", "健康险", "农业保险", "信用卡", "贷款", "证券", "基金", "养老", "寿险", "医疗", "意外险", "旅游险", "工程险", "责任险", "船舶", "航空", "出口信用")

LEGAL_SOURCES = [
    {
        "id": "gov_insurance_law_2015", "title": "中华人民共和国保险法（2015年修正）",
        "publisher": "中国政府网", "url": "https://www.gov.cn/guoqing/2015-09/15/content_2936327.htm",
        "landing_page": "https://www.gov.cn/guoqing/2015-09/15/content_2936327.htm", "published_at": "2015-04-24", "format": "html",
    },
    {
        "id": "gov_compulsory_motor_liability_regulation", "title": "机动车交通事故责任强制保险条例",
        "publisher": "中国政府网", "url": "https://www.gov.cn/zwgk/2006-03/28/content_238737.htm",
        "landing_page": "https://www.gov.cn/zwgk/2006-03/28/content_238737.htm", "published_at": "2006-03-28", "format": "html",
    },
    {
        "id": "gov_road_traffic_safety_law", "title": "中华人民共和国道路交通安全法",
        "publisher": "中国政府网", "url": "https://www.gov.cn/flfg/2011-04/25/content_1859642.htm",
        "landing_page": "https://www.gov.cn/flfg/2011-04/25/content_1859642.htm", "published_at": "2011-04-22", "format": "html",
    },
    {
        "id": "gov_road_traffic_safety_regulation", "title": "中华人民共和国道路交通安全法实施条例",
        "publisher": "中国政府网", "url": "https://www.gov.cn/zwgk/2005-05/23/content_18491.htm",
        "landing_page": "https://www.gov.cn/zwgk/2005-05/23/content_18491.htm", "published_at": "2004-04-30", "format": "html",
    },
    {
        "id": "gov_civil_code_tort_vehicle", "title": "中华人民共和国民法典（侵权责任编）",
        "publisher": "中国政府网", "url": "https://www.gov.cn/xinwen/2020-06/01/content_5516649.htm",
        "landing_page": "https://www.gov.cn/xinwen/2020-06/01/content_5516649.htm", "published_at": "2020-05-28", "format": "html",
    },
    {
        "id": "npc_road_traffic_safety_law_2021", "title": "中华人民共和国道路交通安全法（2021年修正）",
        "publisher": "全国人民代表大会", "url": "https://flk.npc.gov.cn/detail2.html?ZmY4MDgxODE3OTYzNjQwMDE3OTY0MTQyYzYxMjAwMDA%3D",
        "landing_page": "https://flk.npc.gov.cn/", "published_at": "2021-04-29", "format": "html",
    },
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/official_sources_expanded.json")
    parser.add_argument("--output", default="data/motor_insurance/manifest.json")
    args = parser.parse_args()
    source = json.loads(Path(args.input).read_text(encoding="utf-8"))
    selected = []
    for item in source.get("sources", []):
        title = str(item.get("title", ""))
        if not any(term in title for term in TERMS) or any(term in title for term in EXCLUDED):
            continue
        row = dict(item)
        row["domain"] = "motor_insurance_cn"
        row["insurance_type"] = (
            "compulsory" if "交强险" in title else
            "motorcycle" if any(term in title for term in ("摩托车", "拖拉机")) else
            "commercial" if any(term in title for term in ("机动车", "车险", "新能源汽车", "车联网", "车辆增值", "驾乘")) else
            "cross_domain"
        )
        row["topic"] = (
            "complaint" if "投诉" in title else
            "claim" if "理赔" in title else
            "premium" if "业务情况" in title or "费率" in title else
            "coverage"
        )
        row["status"] = "effective" if "征求意见" not in title else "draft"
        row["source_class"] = "public_model_clause" if "示范条款" in title or "专属条款" in title else "financial_regulator"
        row["evaluation_role"] = "hard_negative" if row["insurance_type"] == "cross_domain" or row["status"] == "draft" else "primary"
        selected.append(row)
    existing = {item["id"] for item in selected}
    for legal in LEGAL_SOURCES:
        if legal["id"] in existing:
            continue
        selected.append({
            **legal, "source_class": "financial_regulator", "language": "zh-CN", "jurisdiction": "CN",
            "content_origin": "publisher_original", "domain": "motor_insurance_cn", "insurance_type": "cross_domain",
            "topic": "regulation", "status": "effective", "evaluation_role": "primary",
        })
    payload = {
        "schema_version": 2,
        "dataset_name": "cn_motor_insurance_authoritative_v1_seed",
        "description": "从已核验中国官方来源清单筛选的机动车保险首批种子；公司产品、服务指南和视频将在后续批次加入。",
        "language": "zh-CN",
        "jurisdiction": "CN",
        "domain": "motor_insurance_cn",
        "allowed_hosts": ["iachina.cn", "nfra.gov.cn", "gov.cn", "npc.gov.cn", "flk.npc.gov.cn"],
        "source_policy": {"content_origin": "publisher_original", "generated_content": "forbidden"},
        "sources": selected,
    }
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(target), "source_count": len(selected)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
