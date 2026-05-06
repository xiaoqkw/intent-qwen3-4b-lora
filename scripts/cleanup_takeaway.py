import csv
import json
import shutil
from pathlib import Path
from typing import Dict, List


SYSTEM_PROMPT = (
    "你是中文语音助手的意图识别模型。"
    "请根据用户输入判断唯一最合适的意图类别。"
    "只输出 JSON，格式为 {\"intent\": \"...\"}，不要输出额外解释。"
)
USER_PROMPT_TEMPLATE = "请识别这句话的意图类别：\n{text}"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.jsonl"
BACKUP_DIR = PROJECT_ROOT / "data" / "processed" / "backups" / "takeaway_cleanup_20260506"
BACKUP_TRAIN_PATH = BACKUP_DIR / "train.jsonl"
MANIFEST_PATH = PROJECT_ROOT / "data" / "processed" / "backups" / "takeaway_cleanup_manifest.json"
ANALYSIS_DIR = PROJECT_ROOT / "analysis"
DISPUTED_CSV_PATH = ANALYSIS_DIR / "disputed_validation_cases.csv"

REMOVE_RULES = [
    {
        "text": "打开美团",
        "old_intent": "takeaway_order",
        "reason_category": "out_of_domain_or_bad_label",
        "reason": "打开应用不等于执行外卖下单，保留会污染 takeaway_order 的动作边界。",
    },
    {
        "text": "给餐厅写评论",
        "old_intent": "takeaway_query",
        "reason_category": "out_of_domain_or_bad_label",
        "reason": "写评论既不是下单也不是订单/菜单查询，当前标签空间下保留价值很低。",
    },
]

RELABEL_RULES = [
    {
        "text": "可以点外卖食品的地方",
        "old_intent": "takeaway_order",
        "new_intent": "takeaway_query",
        "reason_category": "order_vs_query_boundary",
        "reason": "核心是在询问哪里能点，不是执行下单。",
    },
    {
        "text": "我能点外卖吗",
        "old_intent": "takeaway_order",
        "new_intent": "takeaway_query",
        "reason_category": "order_vs_query_boundary",
        "reason": "表达的是可用性查询，边界应归 takeaway_query。",
    },
    {
        "text": "打开外卖菜单",
        "old_intent": "takeaway_order",
        "new_intent": "takeaway_query",
        "reason_category": "takeaway_vs_menu_info_overlap",
        "reason": "看菜单属于菜单/信息查询，不是实际下单动作。",
    },
    {
        "text": "调出最近的墨西哥餐厅的菜单",
        "old_intent": "takeaway_order",
        "new_intent": "takeaway_query",
        "reason_category": "takeaway_vs_menu_info_overlap",
        "reason": "调菜单是查信息，不是下单。",
    },
    {
        "text": "找到最近的有外卖服务点梅江饭店",
        "old_intent": "takeaway_order",
        "new_intent": "recommendation_locations",
        "reason_category": "takeaway_vs_location_overlap",
        "reason": "句子核心是找店/找服务点，应归 recommendation_locations。",
    },
    {
        "text": "打电话给最近的墨西哥餐厅",
        "old_intent": "takeaway_order",
        "new_intent": "recommendation_locations",
        "reason_category": "takeaway_vs_location_overlap",
        "reason": "缺少下单内容，更像找最近的店。",
    },
    {
        "text": "给我今天能提供最好比萨的店",
        "old_intent": "takeaway_order",
        "new_intent": "recommendation_locations",
        "reason_category": "takeaway_vs_location_overlap",
        "reason": "是在找店而不是下单。",
    },
]

ADDITIONS = [
    {
        "text": "这家店现在能点外卖吗",
        "intent": "takeaway_query",
        "reason_category": "order_vs_query_boundary",
    },
    {
        "text": "帮我从这家店点一份炒饭",
        "intent": "takeaway_order",
        "reason_category": "order_vs_query_boundary",
    },
    {
        "text": "订单已经下成功了吗",
        "intent": "takeaway_query",
        "reason_category": "order_vs_query_boundary",
    },
    {
        "text": "现在帮我提交这个外卖订单",
        "intent": "takeaway_order",
        "reason_category": "order_vs_query_boundary",
    },
    {
        "text": "我的外卖什么时候送到",
        "intent": "takeaway_query",
        "reason_category": "order_vs_query_boundary",
    },
    {
        "text": "给我下一单宫保鸡丁外卖",
        "intent": "takeaway_order",
        "reason_category": "order_vs_query_boundary",
    },
    {
        "text": "最近能送墨西哥菜的店在哪里",
        "intent": "recommendation_locations",
        "reason_category": "takeaway_vs_location_overlap",
    },
    {
        "text": "帮我从最近那家墨西哥店点一份卷饼",
        "intent": "takeaway_order",
        "reason_category": "takeaway_vs_location_overlap",
    },
    {
        "text": "附近有哪些能送披萨的餐厅",
        "intent": "recommendation_locations",
        "reason_category": "takeaway_vs_location_overlap",
    },
    {
        "text": "从附近那家披萨店订一个大号海鲜披萨",
        "intent": "takeaway_order",
        "reason_category": "takeaway_vs_location_overlap",
    },
    {
        "text": "把这家店的菜单打开给我看",
        "intent": "takeaway_query",
        "reason_category": "takeaway_vs_menu_info_overlap",
    },
    {
        "text": "按照这家店的菜单给我点一份双人套餐",
        "intent": "takeaway_order",
        "reason_category": "takeaway_vs_menu_info_overlap",
    },
    {
        "text": "今天他们家有什么汤",
        "intent": "takeaway_query",
        "reason_category": "takeaway_vs_menu_info_overlap",
    },
    {
        "text": "帮我下单他们家的番茄牛腩面",
        "intent": "takeaway_order",
        "reason_category": "takeaway_vs_menu_info_overlap",
    },
]

SKIPPED = [
    {
        "text": "确认订单",
        "reason_category": "ambiguous_or_low_actionability_request",
        "reason": "既可能表示确认下单，也可能表示查询订单确认状态，本轮不据此构造训练样本。",
    },
    {
        "text": "给我看看附近的外送",
        "reason_category": "ambiguous_or_low_actionability_request",
        "reason": "更像浏览可点外卖对象，动作不足，不直接映射到下单类。",
    },
    {
        "text": "附近有什么地方我可以点外卖",
        "reason_category": "ambiguous_or_low_actionability_request",
        "reason": "明显是可点餐地点查询，不需要通过复制 validation 来补样。",
    },
]

DISPUTED_CASE_DECISIONS = [
    {
        "index": 311,
        "utterance": "确认订单",
        "official_label": "takeaway_order",
        "model_prediction": "takeaway_query",
        "suggested_label": "needs_second_review",
        "affected_intents": "takeaway_order|takeaway_query",
        "dispute_type": "ambiguous_or_low_actionability_request",
        "reviewer_decision": "needs_second_review",
        "rationale": "“确认订单”既可表示执行确认，也可表示确认订单状态，单句边界不稳定。",
        "confidence": "medium",
        "notes": "",
    },
    {
        "index": 371,
        "utterance": "附近有什么地方我可以点外卖",
        "official_label": "takeaway_order",
        "model_prediction": "takeaway_query",
        "suggested_label": "takeaway_query",
        "affected_intents": "takeaway_order|takeaway_query|recommendation_locations",
        "dispute_type": "ambiguous_or_low_actionability_request",
        "reviewer_decision": "prefer_model",
        "rationale": "核心是询问哪里可以点外卖，更像查询可用性而不是执行下单。",
        "confidence": "high",
        "notes": "",
    },
    {
        "index": 497,
        "utterance": "给我看看附近的外送",
        "official_label": "takeaway_order",
        "model_prediction": "takeaway_query",
        "suggested_label": "takeaway_query",
        "affected_intents": "takeaway_order|takeaway_query",
        "dispute_type": "ambiguous_or_low_actionability_request",
        "reviewer_decision": "prefer_model",
        "rationale": "更像浏览附近可送餐选项，不是实际下单。",
        "confidence": "high",
        "notes": "",
    },
    {
        "index": 498,
        "utterance": "打开互联网",
        "official_label": "takeaway_order",
        "model_prediction": "news_query",
        "suggested_label": "needs_second_review",
        "affected_intents": "takeaway_order|news_query",
        "dispute_type": "out_of_domain_or_bad_label",
        "reviewer_decision": "needs_second_review",
        "rationale": "句子与外卖域几乎无关，疑似噪声或明显错标。",
        "confidence": "high",
        "notes": "",
    },
    {
        "index": 658,
        "utterance": "最近的南京塔可墨西哥餐厅",
        "official_label": "takeaway_order",
        "model_prediction": "recommendation_locations",
        "suggested_label": "recommendation_locations",
        "affected_intents": "takeaway_order|recommendation_locations",
        "dispute_type": "takeaway_vs_location_overlap",
        "reviewer_decision": "prefer_model",
        "rationale": "是找店而非下单，应归 recommendation_locations。",
        "confidence": "high",
        "notes": "",
    },
]


def load_jsonl(path: Path) -> List[Dict]:
    records: List[Dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    return records


def write_jsonl(path: Path, records: List[Dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def extract_text(record: Dict) -> str:
    return record["messages"][1]["content"].split("\n", 1)[1]


def extract_intent(record: Dict) -> str:
    return json.loads(record["messages"][-1]["content"])["intent"]


def set_intent(record: Dict, intent: str) -> None:
    record["messages"][-1]["content"] = json.dumps({"intent": intent}, ensure_ascii=False)


def build_record(text: str, intent: str) -> Dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_PROMPT_TEMPLATE.format(text=text)},
            {"role": "assistant", "content": json.dumps({"intent": intent}, ensure_ascii=False)},
        ]
    }


def ensure_backup() -> None:
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    if not BACKUP_TRAIN_PATH.exists():
        shutil.copy2(TRAIN_PATH, BACKUP_TRAIN_PATH)


def apply_removals(records: List[Dict]) -> List[Dict]:
    kept_records: List[Dict] = []
    removals_by_key = {(rule["text"], rule["old_intent"]): rule for rule in REMOVE_RULES}
    for record in records:
        key = (extract_text(record), extract_intent(record))
        if key in removals_by_key:
            continue
        kept_records.append(record)
    return kept_records


def apply_relabels(records: List[Dict]) -> List[Dict]:
    relabel_map = {(rule["text"], rule["old_intent"]): rule for rule in RELABEL_RULES}
    already_relabelled = {(rule["text"], rule["new_intent"]): 0 for rule in RELABEL_RULES}

    for record in records:
        text = extract_text(record)
        intent = extract_intent(record)
        key = (text, intent)
        if key in relabel_map:
            rule = relabel_map[key]
            set_intent(record, rule["new_intent"])
        else:
            for rule in RELABEL_RULES:
                if text == rule["text"] and intent == rule["new_intent"]:
                    already_relabelled[(rule["text"], rule["new_intent"])] += 1

    for rule in RELABEL_RULES:
        matched = any(
            extract_text(record) == rule["text"] and extract_intent(record) == rule["new_intent"]
            for record in records
        )
        if not matched:
            raise ValueError(f"未找到需要重标的样本: {(rule['text'], rule['old_intent'])}")
    return records


def append_additions(records: List[Dict]) -> List[Dict]:
    existing_pairs = {(extract_text(record), extract_intent(record)) for record in records}
    for item in ADDITIONS:
        pair = (item["text"], item["intent"])
        if pair in existing_pairs:
            continue
        records.append(build_record(item["text"], item["intent"]))
        existing_pairs.add(pair)
    return records


def write_manifest() -> None:
    grouped = {
        "order_vs_query_boundary": {"relabeled": [], "added": [], "removed": [], "skipped": []},
        "takeaway_vs_location_overlap": {"relabeled": [], "added": [], "removed": [], "skipped": []},
        "takeaway_vs_menu_info_overlap": {"relabeled": [], "added": [], "removed": [], "skipped": []},
        "out_of_domain_or_bad_label": {"relabeled": [], "added": [], "removed": [], "skipped": []},
        "ambiguous_or_low_actionability_request": {"relabeled": [], "added": [], "removed": [], "skipped": []},
    }

    for item in REMOVE_RULES:
        grouped[item["reason_category"]]["removed"].append(item)
    for item in RELABEL_RULES:
        grouped[item["reason_category"]]["relabeled"].append(item)
    for item in ADDITIONS:
        grouped[item["reason_category"]]["added"].append(item)
    for item in SKIPPED:
        grouped[item["reason_category"]]["skipped"].append(item)

    payload = {
        "backup_dir": str(BACKUP_DIR),
        "target_intents": ["takeaway_order", "takeaway_query"],
        "train_optimization_by_cause": grouped,
        "analysis": {
            "disputed_validation_cases": str(DISPUTED_CSV_PATH),
            "disputed_validation_rule": "只记录 official_label 可疑或 needs_second_review 的 validation 样本；训练集优化基于模式归因，不直接复制 validation 原句。",
        },
    }
    with MANIFEST_PATH.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def load_existing_disputed_rows() -> List[Dict]:
    if not DISPUTED_CSV_PATH.exists():
        return []
    with DISPUTED_CSV_PATH.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_disputed_csv() -> None:
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    existing_rows = load_existing_disputed_rows()
    existing_indexes = {int(row["index"]) for row in existing_rows}
    new_rows: List[Dict] = []
    for decision in DISPUTED_CASE_DECISIONS:
        if decision["index"] in existing_indexes:
            continue
        new_rows.append(
            {
                "split": "validation",
                "index": str(decision["index"]),
                "utterance": decision["utterance"],
                "official_label": decision["official_label"],
                "model_prediction": decision["model_prediction"],
                "suggested_label": decision["suggested_label"],
                "affected_intents": decision["affected_intents"],
                "dispute_type": decision["dispute_type"],
                "reviewer_decision": decision["reviewer_decision"],
                "rationale": decision["rationale"],
                "confidence": decision["confidence"],
                "reviewer": "codex_seed",
                "review_date": "2026-05-06",
                "notes": decision["notes"],
            }
        )

    fieldnames = [
        "split",
        "index",
        "utterance",
        "official_label",
        "model_prediction",
        "suggested_label",
        "affected_intents",
        "dispute_type",
        "reviewer_decision",
        "rationale",
        "confidence",
        "reviewer",
        "review_date",
        "notes",
    ]
    with DISPUTED_CSV_PATH.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in existing_rows + new_rows:
            writer.writerow(row)


def main() -> None:
    ensure_backup()
    records = load_jsonl(TRAIN_PATH)
    records = apply_removals(records)
    records = apply_relabels(records)
    records = append_additions(records)
    write_jsonl(TRAIN_PATH, records)
    write_manifest()
    write_disputed_csv()
    print(
        json.dumps(
            {
                "train_path": str(TRAIN_PATH),
                "backup_path": str(BACKUP_TRAIN_PATH),
                "manifest_path": str(MANIFEST_PATH),
                "disputed_csv_path": str(DISPUTED_CSV_PATH),
                "final_train_count": len(records),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
