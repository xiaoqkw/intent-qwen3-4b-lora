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
BACKUP_DIR = PROJECT_ROOT / "data" / "processed" / "backups" / "calendar_events_cleanup_20260506"
BACKUP_TRAIN_PATH = BACKUP_DIR / "train.jsonl"
MANIFEST_PATH = PROJECT_ROOT / "data" / "processed" / "backups" / "calendar_events_cleanup_manifest.json"
ANALYSIS_DIR = PROJECT_ROOT / "analysis"
DISPUTED_CSV_PATH = ANALYSIS_DIR / "disputed_validation_cases.csv"
CALENDAR_BAD_CASE_PATH = PROJECT_ROOT / "eval" / "intent_eval_validation" / "bad_case" / "calendar_query.json"
EVENTS_BAD_CASE_PATH = PROJECT_ROOT / "eval" / "intent_eval_validation" / "bad_case" / "recommendation_events.json"

REMOVE_RULES = [
    {
        "text": "请搜索当地活动",
        "old_intent": "recommendation_events",
        "reason_category": "ambiguous_or_low_quality_utterance",
        "reason": "表达过于泛化，既不说明活动类型也缺少时空约束，保留会放大 recommendation_events 的兜底倾向。",
    },
]

RELABEL_RULES = [
    {
        "text": "看一下演出什么时候开始",
        "old_intent": "calendar_query",
        "new_intent": "recommendation_events",
        "reason_category": "calendar_vs_event_info_overlap",
        "reason": "询问公共演出的开始时间，更像活动信息查询而非个人日历查询。",
    },
    {
        "text": "齐白石的展览何时举办",
        "old_intent": "calendar_query",
        "new_intent": "recommendation_events",
        "reason_category": "calendar_vs_event_info_overlap",
        "reason": "围绕展览举办时间的公共活动信息查询，边界应归 recommendation_events。",
    },
    {
        "text": "列出纽约的所有万圣节活动",
        "old_intent": "calendar_query",
        "new_intent": "recommendation_events",
        "reason_category": "calendar_vs_event_info_overlap",
        "reason": "核心是检索城市公共活动，不应由 calendar_query 承接。",
    },
    {
        "text": "告诉我即将到来的二零一七年金鸡百花奖的细节",
        "old_intent": "calendar_query",
        "new_intent": "recommendation_events",
        "reason_category": "calendar_vs_event_info_overlap",
        "reason": "活动详情查询，不属于个人日历域。",
    },
    {
        "text": "我想知道更多关于年度茶话会的细节",
        "old_intent": "calendar_query",
        "new_intent": "recommendation_events",
        "reason_category": "calendar_vs_event_info_overlap",
        "reason": "关注公共活动细节，应该与 recommendation_events 对齐。",
    },
    {
        "text": "发生了什么",
        "old_intent": "recommendation_events",
        "new_intent": "news_query",
        "reason_category": "events_vs_news_overlap",
        "reason": "通用“发生了什么”表达更像新闻/时事查询，继续留在 recommendation_events 会污染事件推荐边界。",
    },
    {
        "text": "这周我附近发生了什么",
        "old_intent": "recommendation_events",
        "new_intent": "news_query",
        "reason_category": "events_vs_news_overlap",
        "reason": "以“发生了什么”为核心，更接近本地新闻而不是活动推荐。",
    },
    {
        "text": "附近发生的任何事件",
        "old_intent": "recommendation_events",
        "new_intent": "news_query",
        "reason_category": "events_vs_news_overlap",
        "reason": "语义核心仍是发生事件的查询，而非推荐参加的活动。",
    },
    {
        "text": "这里正发什么事",
        "old_intent": "recommendation_events",
        "new_intent": "news_query",
        "reason_category": "events_vs_news_overlap",
        "reason": "虽是口语化表达，但语义属于“这里发生了什么事”。",
    },
    {
        "text": "电影院最近有什么好剧吗",
        "old_intent": "recommendation_events",
        "new_intent": "recommendation_movies",
        "reason_category": "events_vs_movies_overlap",
        "reason": "影院、最近、好剧组合明显是电影推荐场景，不应由活动推荐类承接。",
    },
]

ADDITIONS = [
    {
        "text": "我后天下午还有会议安排吗",
        "intent": "calendar_query",
        "reason_category": "query_vs_set_boundary",
    },
    {
        "text": "帮我安排后天下午的会议",
        "intent": "calendar_set",
        "reason_category": "query_vs_set_boundary",
    },
    {
        "text": "我下周三晚上的日程是什么",
        "intent": "calendar_query",
        "reason_category": "query_vs_set_boundary",
    },
    {
        "text": "提醒我下周三晚上开会",
        "intent": "calendar_set",
        "reason_category": "query_vs_set_boundary",
    },
    {
        "text": "这周附近有什么艺术展",
        "intent": "recommendation_events",
        "reason_category": "calendar_vs_event_info_overlap",
    },
    {
        "text": "这场公开讲座什么时候开始",
        "intent": "recommendation_events",
        "reason_category": "calendar_vs_event_info_overlap",
    },
    {
        "text": "我下次和老板开会是什么时候",
        "intent": "calendar_query",
        "reason_category": "calendar_vs_event_info_overlap",
    },
    {
        "text": "高铁明天最早几点发车",
        "intent": "transport_query",
        "reason_category": "calendar_vs_domain_schedule_overlap",
    },
    {
        "text": "这家公司是哪一年开业的",
        "intent": "qa_factoid",
        "reason_category": "calendar_vs_domain_schedule_overlap",
    },
    {
        "text": "下周五的复诊预约在几点",
        "intent": "calendar_query",
        "reason_category": "calendar_vs_domain_schedule_overlap",
    },
    {
        "text": "武汉今天有什么本地新闻",
        "intent": "news_query",
        "reason_category": "events_vs_news_overlap",
    },
    {
        "text": "武汉这周有什么公开活动",
        "intent": "recommendation_events",
        "reason_category": "events_vs_news_overlap",
    },
    {
        "text": "这周附近有什么演出活动",
        "intent": "recommendation_events",
        "reason_category": "events_vs_news_overlap",
    },
    {
        "text": "今天本地出了什么新闻",
        "intent": "news_query",
        "reason_category": "events_vs_news_overlap",
    },
    {
        "text": "今晚附近有什么戏剧演出",
        "intent": "recommendation_events",
        "reason_category": "events_vs_movies_overlap",
    },
    {
        "text": "今晚有什么电影上映",
        "intent": "recommendation_movies",
        "reason_category": "events_vs_movies_overlap",
    },
    {
        "text": "这周有哪些音乐会可以参加",
        "intent": "recommendation_events",
        "reason_category": "events_vs_movies_overlap",
    },
    {
        "text": "电影院最近上映了哪些新片",
        "intent": "recommendation_movies",
        "reason_category": "events_vs_movies_overlap",
    },
    {
        "text": "神农架最近有什么值得参加的活动",
        "intent": "recommendation_events",
        "reason_category": "events_vs_list_generation_overlap",
    },
    {
        "text": "给我列一个去神农架游玩的准备清单",
        "intent": "lists_createoradd",
        "reason_category": "events_vs_list_generation_overlap",
    },
]

SKIPPED = [
    {
        "text": "规划",
        "reason_category": "ambiguous_or_low_quality_utterance",
        "reason": "单词级输入，缺少任务目标和对象，不用训练样本强行教会模型映射到 calendar_query。",
    },
    {
        "text": "细节",
        "reason_category": "ambiguous_or_low_quality_utterance",
        "reason": "碎片表达，跨多个域可成立，不适合用作稳定监督。",
    },
    {
        "text": "那种旗帜骑行最好",
        "reason_category": "ambiguous_or_low_quality_utterance",
        "reason": "低质量样本，语义不完整，不据此构造训练集。",
    },
]

DISPUTED_CASE_DECISIONS = [
    {
        "index": 852,
        "utterance": "告诉我我朋友家明的公司的开业日期",
        "official_label": "calendar_query",
        "model_prediction": "email_querycontact",
        "suggested_label": "qa_factoid",
        "affected_intents": "calendar_query|qa_factoid|email_querycontact",
        "dispute_type": "calendar_vs_domain_schedule_overlap",
        "reviewer_decision": "needs_second_review",
        "rationale": "句子核心是询问实体的开业日期，更像事实日期查询；是否带联系人属性需二审统一口径。",
        "confidence": "medium",
        "notes": "",
    },
    {
        "index": 956,
        "utterance": "明天火车什么时候开",
        "official_label": "calendar_query",
        "model_prediction": "transport_query",
        "suggested_label": "transport_query",
        "affected_intents": "calendar_query|transport_query",
        "dispute_type": "calendar_vs_domain_schedule_overlap",
        "reviewer_decision": "prefer_model",
        "rationale": "火车时刻属于交通查询，不应为了 calendar_query 指标反向污染训练集。",
        "confidence": "high",
        "notes": "",
    },
    {
        "index": 972,
        "utterance": "苏珊的生日是三月一日是真的吗",
        "official_label": "calendar_query",
        "model_prediction": "qa_factoid",
        "suggested_label": "qa_factoid",
        "affected_intents": "calendar_query|qa_factoid",
        "dispute_type": "calendar_vs_domain_schedule_overlap",
        "reviewer_decision": "prefer_model",
        "rationale": "这是事实核验句式，不是个人日历查询。",
        "confidence": "high",
        "notes": "",
    },
    {
        "index": 984,
        "utterance": "今天早上六点四十五分有什么消息",
        "official_label": "calendar_query",
        "model_prediction": "news_query",
        "suggested_label": "news_query",
        "affected_intents": "calendar_query|news_query",
        "dispute_type": "calendar_vs_domain_schedule_overlap",
        "reviewer_decision": "prefer_model",
        "rationale": "核心触发词是“消息”，更接近新闻查询。",
        "confidence": "high",
        "notes": "",
    },
    {
        "index": 992,
        "utterance": "今晚的足球赛的精彩部分是什么",
        "official_label": "calendar_query",
        "model_prediction": "general_quirky",
        "suggested_label": "needs_second_review",
        "affected_intents": "calendar_query|general_quirky|recommendation_events",
        "dispute_type": "ambiguous_or_low_quality_utterance",
        "reviewer_decision": "needs_second_review",
        "rationale": "既不像个人日历查询，也不完全是活动推荐，需二审确定是否属于赛事信息类。",
        "confidence": "low",
        "notes": "",
    },
    {
        "index": 1043,
        "utterance": "细节",
        "official_label": "calendar_query",
        "model_prediction": "general_quirky",
        "suggested_label": "needs_second_review",
        "affected_intents": "calendar_query|general_quirky",
        "dispute_type": "ambiguous_or_low_quality_utterance",
        "reviewer_decision": "needs_second_review",
        "rationale": "碎片输入没有提供对象，单句无法唯一映射到 calendar_query。",
        "confidence": "high",
        "notes": "",
    },
    {
        "index": 1668,
        "utterance": "我有什么新的探探配对吗",
        "official_label": "calendar_query",
        "model_prediction": "social_query",
        "suggested_label": "social_query",
        "affected_intents": "calendar_query|social_query",
        "dispute_type": "calendar_vs_domain_schedule_overlap",
        "reviewer_decision": "prefer_model",
        "rationale": "查询社交配对结果，应归 social_query。",
        "confidence": "high",
        "notes": "",
    },
    {
        "index": 961,
        "utterance": "那次活动发生了什么事",
        "official_label": "recommendation_events",
        "model_prediction": "calendar_query",
        "suggested_label": "needs_second_review",
        "affected_intents": "recommendation_events|calendar_query|news_query",
        "dispute_type": "ambiguous_or_low_quality_utterance",
        "reviewer_decision": "needs_second_review",
        "rationale": "句子既可能询问活动详情，也可能询问活动经过，边界不稳。",
        "confidence": "low",
        "notes": "",
    },
    {
        "index": 1027,
        "utterance": "搜索特定日期最近发生的事情",
        "official_label": "recommendation_events",
        "model_prediction": "news_query",
        "suggested_label": "news_query",
        "affected_intents": "recommendation_events|news_query",
        "dispute_type": "events_vs_news_overlap",
        "reviewer_decision": "prefer_model",
        "rationale": "核心是搜索最近发生的事情，语义更偏新闻而非活动推荐。",
        "confidence": "high",
        "notes": "",
    },
    {
        "index": 1396,
        "utterance": "游玩神农架国家公园的时候列一个游玩清单",
        "official_label": "recommendation_events",
        "model_prediction": "lists_createoradd",
        "suggested_label": "lists_createoradd",
        "affected_intents": "recommendation_events|lists_createoradd",
        "dispute_type": "events_vs_list_generation_overlap",
        "reviewer_decision": "prefer_model",
        "rationale": "句子核心动作是列清单，而不是推荐活动。",
        "confidence": "high",
        "notes": "",
    },
    {
        "index": 1411,
        "utterance": "那种旗帜骑行最好",
        "official_label": "recommendation_events",
        "model_prediction": "general_quirky",
        "suggested_label": "needs_second_review",
        "affected_intents": "recommendation_events|general_quirky",
        "dispute_type": "ambiguous_or_low_quality_utterance",
        "reviewer_decision": "needs_second_review",
        "rationale": "样本文本质量差，语义残缺，不适合作为稳定评测依据。",
        "confidence": "low",
        "notes": "",
    },
    {
        "index": 1414,
        "utterance": "武汉市发生了什么事",
        "official_label": "recommendation_events",
        "model_prediction": "news_query",
        "suggested_label": "news_query",
        "affected_intents": "recommendation_events|news_query",
        "dispute_type": "events_vs_news_overlap",
        "reviewer_decision": "prefer_model",
        "rationale": "更像本地新闻查询，而不是活动推荐。",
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
        if already_relabelled[(rule["text"], rule["new_intent"])] == 0:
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
        "query_vs_set_boundary": {"relabeled": [], "added": [], "removed": [], "skipped": []},
        "calendar_vs_event_info_overlap": {"relabeled": [], "added": [], "removed": [], "skipped": []},
        "calendar_vs_domain_schedule_overlap": {"relabeled": [], "added": [], "removed": [], "skipped": []},
        "events_vs_news_overlap": {"relabeled": [], "added": [], "removed": [], "skipped": []},
        "events_vs_movies_overlap": {"relabeled": [], "added": [], "removed": [], "skipped": []},
        "events_vs_list_generation_overlap": {"relabeled": [], "added": [], "removed": [], "skipped": []},
        "ambiguous_or_low_quality_utterance": {"relabeled": [], "added": [], "removed": [], "skipped": []},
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
        "target_intents": ["calendar_query", "recommendation_events"],
        "train_optimization_by_cause": grouped,
        "analysis": {
            "disputed_validation_cases": str(DISPUTED_CSV_PATH),
            "disputed_validation_rule": "仅将 validation 中 official_label 可疑或 needs_second_review 的样本记入 disputed；训练集优化基于归因模式，而非直接复制 validation 原句。",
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

    all_rows = existing_rows + new_rows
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
        for row in all_rows:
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
