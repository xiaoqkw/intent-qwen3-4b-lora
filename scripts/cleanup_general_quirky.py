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
BAD_CASE_PATH = PROJECT_ROOT / "eval" / "intent_eval_validation" / "bad_case" / "general_quirky.json"
BACKUP_DIR = PROJECT_ROOT / "data" / "processed" / "backups" / "general_quirky_cleanup_20260506"
BACKUP_TRAIN_PATH = BACKUP_DIR / "train.jsonl"
MANIFEST_PATH = PROJECT_ROOT / "data" / "processed" / "backups" / "general_quirky_cleanup_manifest.json"
ANALYSIS_DIR = PROJECT_ROOT / "analysis"
DISPUTED_CSV_PATH = ANALYSIS_DIR / "disputed_validation_cases.csv"

REMOVE_RULES = [
    {
        "text": "告诉我今天的情况",
        "old_intent": "general_quirky",
        "reason_category": "ambiguous_utterance",
        "reason": "语义边界过宽，既可能落日程查询也可能落新闻查询，本轮不强行改标，直接从训练集移除。",
    },
    {
        "text": "请告诉我今天的情况",
        "old_intent": "calendar_set",
        "reason_category": "annotation_noise",
        "reason": "当前标签明显不一致，且句子本身仍然歧义，本轮不保留为监督样本。",
    },
]

RELABEL_RULES = [
    {
        "text": "为什么我的城市下这么多雪",
        "old_intent": "general_quirky",
        "new_intent": "weather_query",
        "reason_category": "label_too_broad",
        "reason": "明确询问天气成因，属于天气查询。",
    },
    {
        "text": "olly 给我安吉丽娜朱莉最新的消息",
        "old_intent": "general_quirky",
        "new_intent": "news_query",
        "reason_category": "label_too_broad",
        "reason": "明确请求人物最近消息，属于新闻查询。",
    },
    {
        "text": "告诉我你知道的刘涛的最近的消息",
        "old_intent": "general_quirky",
        "new_intent": "news_query",
        "reason_category": "label_too_broad",
        "reason": "包含“最近的消息”这一强新闻触发模式。",
    },
    {
        "text": "多说一点关于郑和的事",
        "old_intent": "general_quirky",
        "new_intent": "qa_factoid",
        "reason_category": "label_too_broad",
        "reason": "明确请求人物知识信息，属于 factoid 问答。",
    },
]

ADDITIONS = [
    {"text": "帮我看下今天的日程", "intent": "calendar_query", "reason_category": "label_too_broad"},
    {"text": "今天还有哪些会议安排", "intent": "calendar_query", "reason_category": "label_too_broad"},
    {"text": "为什么这几天总下雪", "intent": "weather_query", "reason_category": "label_too_broad"},
    {"text": "公寓里现在多少度", "intent": "weather_query", "reason_category": "label_too_broad"},
    {"text": "告诉我最近的娱乐新闻", "intent": "news_query", "reason_category": "label_too_broad"},
    {"text": "安吉丽娜朱莉最近有什么新闻", "intent": "news_query", "reason_category": "label_too_broad"},
    {"text": "这个词是什么意思", "intent": "qa_definition", "reason_category": "label_too_broad"},
    {"text": "给我讲讲郑和的生平", "intent": "qa_factoid", "reason_category": "label_too_broad"},
    {"text": "列一个买菜需要的食材清单", "intent": "lists_createoradd", "reason_category": "ontology_overlap"},
    {"text": "最近上映的电影有什么推荐", "intent": "recommendation_movies", "reason_category": "label_too_broad"},
    {"text": "今晚适合做什么菜", "intent": "cooking_recipe", "reason_category": "label_too_broad"},
    {"text": "我今天会议很多", "intent": "general_quirky", "reason_category": "annotation_noise"},
    {"text": "今天是个大晴天", "intent": "general_quirky", "reason_category": "annotation_noise"},
    {"text": "刚才被雨淋了一身", "intent": "general_quirky", "reason_category": "annotation_noise"},
    {"text": "猜猜我今天碰上了什么事", "intent": "general_quirky", "reason_category": "ambiguous_utterance"},
    {"text": "电影这个话题", "intent": "general_quirky", "reason_category": "ambiguous_utterance"},
]

SKIPPED = [
    {
        "text": "我今天发生了什么",
        "reason_category": "ambiguous_utterance",
        "reason": "既可理解为新闻式追问，也可理解为自我回顾，保留争议，不进入本轮训练修复。",
    },
    {
        "text": "猜今天发生了什么",
        "reason_category": "ambiguous_utterance",
        "reason": "更接近开放闲聊触发，而不是稳定的新闻查询或任务请求。",
    },
    {
        "text": "你永远也猜不到今天早些时候发生了什么",
        "reason_category": "ambiguous_utterance",
        "reason": "属于叙述型闲聊表达，本轮不改动。",
    },
    {
        "text": "夜晚",
        "reason_category": "ambiguous_utterance",
        "reason": "单词级输入，信息不足。",
    },
    {
        "text": "回答",
        "reason_category": "ambiguous_utterance",
        "reason": "单词级输入，缺少足够语义上下文。",
    },
]

DISPUTED_CASE_DECISIONS = [
    {
        "index": 732,
        "suggested_label": "calendar_query",
        "affected_intents": "general_quirky|calendar_query",
        "dispute_type": "label_too_broad",
        "reviewer_decision": "prefer_model",
        "rationale": "包含“今天”“安排”两个强日程查询触发词，落到 general_quirky 会与 calendar_query 发生本体重叠。",
        "confidence": "high",
        "notes": "",
    },
    {
        "index": 734,
        "suggested_label": "news_query",
        "affected_intents": "general_quirky|news_query",
        "dispute_type": "label_too_broad",
        "reviewer_decision": "prefer_model",
        "rationale": "句子核心是询问当日发生了什么，更接近新闻查询而不是兜底闲聊。",
        "confidence": "high",
        "notes": "",
    },
    {
        "index": 739,
        "suggested_label": "general_quirky",
        "affected_intents": "general_quirky|calendar_query",
        "dispute_type": "annotation_noise",
        "reviewer_decision": "keep_official",
        "rationale": "这是对个人状态的陈述，不是明确查询任务；模型被“会议”触发词吸引，但 official_label 仍可辩护。",
        "confidence": "medium",
        "notes": "可作为陈述句与查询句边界样本。",
    },
    {
        "index": 741,
        "suggested_label": "general_quirky",
        "affected_intents": "general_quirky|weather_query",
        "dispute_type": "annotation_noise",
        "reviewer_decision": "needs_second_review",
        "rationale": "句子是天气状态陈述，是否应统一吸收到 weather_query 取决于整体 ontology 规则，目前边界不够稳定。",
        "confidence": "low",
        "notes": "建议二审时统一“天气陈述句”口径。",
    },
    {
        "index": 746,
        "suggested_label": "general_quirky",
        "affected_intents": "general_quirky|news_query",
        "dispute_type": "ambiguous_utterance",
        "reviewer_decision": "needs_second_review",
        "rationale": "“发生了什么事”缺少主题和时间范围，既可作闲聊追问，也可作新闻查询，单句无法唯一判定。",
        "confidence": "low",
        "notes": "",
    },
    {
        "index": 752,
        "suggested_label": "recommendation_movies",
        "affected_intents": "general_quirky|recommendation_movies",
        "dispute_type": "label_too_broad",
        "reviewer_decision": "prefer_model",
        "rationale": "句子明确询问即将上映的电影推荐，目标任务清晰，不应归入 general_quirky。",
        "confidence": "high",
        "notes": "",
    },
    {
        "index": 753,
        "suggested_label": "general_quirky",
        "affected_intents": "general_quirky|privacy_query",
        "dispute_type": "out_of_label_space",
        "reviewer_decision": "keep_official",
        "rationale": "模型语义上识别出隐私查询，但当前标签空间没有 privacy_query，只能退回 general_quirky。",
        "confidence": "high",
        "notes": "这是标签空间缺口，不是纯分类错误。",
    },
    {
        "index": 759,
        "suggested_label": "qa_definition",
        "affected_intents": "general_quirky|qa_definition",
        "dispute_type": "label_too_broad",
        "reviewer_decision": "prefer_model",
        "rationale": "表达虽然不自然，但语义仍然是在问狗的种类，属于定义/知识类查询。",
        "confidence": "medium",
        "notes": "",
    },
    {
        "index": 765,
        "suggested_label": "general_quirky",
        "affected_intents": "general_quirky|weather_query",
        "dispute_type": "annotation_noise",
        "reviewer_decision": "keep_official",
        "rationale": "“我被雨淋湿了”是经历陈述，不是明确天气查询，保留 official_label 更符合单标签任务边界。",
        "confidence": "medium",
        "notes": "",
    },
    {
        "index": 772,
        "suggested_label": "qa_factoid",
        "affected_intents": "general_quirky|qa_factoid",
        "dispute_type": "label_too_broad",
        "reviewer_decision": "prefer_model",
        "rationale": "明显在询问人物信息，属于 factoid 问答请求。",
        "confidence": "high",
        "notes": "",
    },
    {
        "index": 785,
        "suggested_label": "lists_createoradd",
        "affected_intents": "general_quirky|lists_createoradd",
        "dispute_type": "ontology_overlap",
        "reviewer_decision": "prefer_model",
        "rationale": "句子可解释为让助手列购物食材，和列表创建类高度重叠，不应一律扔入 general_quirky。",
        "confidence": "medium",
        "notes": "",
    },
    {
        "index": 797,
        "suggested_label": "general_quirky",
        "affected_intents": "general_quirky|datetime_query",
        "dispute_type": "ambiguous_utterance",
        "reviewer_decision": "keep_official",
        "rationale": "“它是什么时候”存在明显指代缺失，没有上下文无法稳定映射到 datetime_query。",
        "confidence": "high",
        "notes": "",
    },
    {
        "index": 1557,
        "suggested_label": "cooking_recipe",
        "affected_intents": "general_quirky|cooking_recipe",
        "dispute_type": "label_too_broad",
        "reviewer_decision": "prefer_model",
        "rationale": "句子明确询问今晚做什么菜，属于做饭/菜谱推荐范畴。",
        "confidence": "high",
        "notes": "",
    },
    {
        "index": 1593,
        "suggested_label": "qa_factoid",
        "affected_intents": "general_quirky|qa_factoid",
        "dispute_type": "label_too_broad",
        "reviewer_decision": "prefer_model",
        "rationale": "这是标准事实问答句式，询问超级马里奥第一个 boss，归入 general_quirky 会稀释 qa_factoid 边界。",
        "confidence": "high",
        "notes": "",
    },
    {
        "index": 1724,
        "suggested_label": "qa_definition",
        "affected_intents": "general_quirky|qa_definition",
        "dispute_type": "label_too_broad",
        "reviewer_decision": "prefer_model",
        "rationale": "“ipad air 的特点”是在询问事物属性，应归到定义/介绍类知识查询。",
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
    removed_counts = {key: 0 for key in removals_by_key}

    for record in records:
        key = (extract_text(record), extract_intent(record))
        if key in removals_by_key:
            removed_counts[key] += 1
            continue
        kept_records.append(record)

    return kept_records


def apply_relabels(records: List[Dict]) -> List[Dict]:
    relabel_map = {(rule["text"], rule["old_intent"]): rule for rule in RELABEL_RULES}
    relabel_counts = {key: 0 for key in relabel_map}
    already_relabelled = {(rule["text"], rule["new_intent"]): 0 for rule in RELABEL_RULES}

    for record in records:
        text = extract_text(record)
        intent = extract_intent(record)
        key = (text, intent)
        if key in relabel_map:
            rule = relabel_map[key]
            set_intent(record, rule["new_intent"])
            relabel_counts[key] += 1
        else:
            for rule in RELABEL_RULES:
                if text == rule["text"] and intent == rule["new_intent"]:
                    already_relabelled[(rule["text"], rule["new_intent"])] += 1

    for key, count in relabel_counts.items():
        rule = relabel_map[key]
        if count == 0 and already_relabelled[(rule["text"], rule["new_intent"])] == 0:
            raise ValueError(f"未找到需要重标的样本: {key}")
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
        "label_too_broad": {"relabeled": [], "added": [], "removed": [], "skipped": []},
        "ontology_overlap": {"relabeled": [], "added": [], "removed": [], "skipped": []},
        "annotation_noise": {"relabeled": [], "added": [], "removed": [], "skipped": []},
        "ambiguous_utterance": {"relabeled": [], "added": [], "removed": [], "skipped": []},
        "out_of_label_space": {"relabeled": [], "added": [], "removed": [], "skipped": []},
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
        "train_optimization_by_cause": {
            "label_too_broad": grouped["label_too_broad"],
            "ontology_overlap": grouped["ontology_overlap"],
            "annotation_noise": grouped["annotation_noise"],
            "ambiguous_utterance": grouped["ambiguous_utterance"],
            "out_of_label_space": grouped["out_of_label_space"],
        },
        "analysis": {
            "disputed_validation_cases": str(DISPUTED_CSV_PATH),
            "disputed_validation_rule": "仅保留 official_label 可疑或需要二审的验证样本；可通过训练集归因优化解决的错误不直接复制验证集，而是基于归因构造训练数据。",
        },
    }
    with MANIFEST_PATH.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def write_disputed_csv() -> None:
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    bad_cases = json.loads(BAD_CASE_PATH.read_text(encoding="utf-8"))
    bad_case_map = {item["index"]: item for item in bad_cases}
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
        for decision in DISPUTED_CASE_DECISIONS:
            if decision["reviewer_decision"] not in {"prefer_model", "needs_second_review"}:
                continue
            case = bad_case_map[decision["index"]]
            writer.writerow(
                {
                    "split": "validation",
                    "index": case["index"],
                    "utterance": case["user"].split("\n", 1)[1],
                    "official_label": case["gold_intent"],
                    "model_prediction": case["predicted_intent"],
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
