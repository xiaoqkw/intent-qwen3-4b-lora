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
BAD_CASE_PATH = PROJECT_ROOT / "eval" / "intent_eval_validation" / "bad_case" / "other.json"
BACKUP_DIR = PROJECT_ROOT / "data" / "processed" / "backups" / "other_cleanup_20260506"
BACKUP_TRAIN_PATH = BACKUP_DIR / "train.jsonl"
MANIFEST_PATH = BACKUP_DIR / "other_cleanup_manifest.json"
ANALYSIS_DIR = PROJECT_ROOT / "analysis"
DISPUTED_CSV_PATH = ANALYSIS_DIR / "disputed_validation_cases_other.csv"

REMOVE_RULES = [
    {
        "text": "冷冻",
        "old_intent": "cooking_recipe",
        "reason_category": "ambiguous_utterance",
        "reason": "单词级输入，缺少烹饪动作和对象，无法稳定落到菜谱类。",
    },
    {
        "text": "脱水",
        "old_intent": "cooking_recipe",
        "reason_category": "ambiguous_utterance",
        "reason": "只有属性词，没有明确的做饭/食谱任务目标。",
    },
    {
        "text": "食谱",
        "old_intent": "cooking_recipe",
        "reason_category": "ambiguous_utterance",
        "reason": "过短泛词，会把 cooking_recipe 拉向无对象短句。",
    },
    {
        "text": "一日三餐",
        "old_intent": "cooking_recipe",
        "reason_category": "ambiguous_utterance",
        "reason": "主题词而非任务请求，不适合作为菜谱监督样本。",
    },
    {
        "text": "蔬菜",
        "old_intent": "cooking_recipe",
        "reason_category": "ambiguous_utterance",
        "reason": "食材名缺少动作和意图边界，容易污染菜谱类。",
    },
    {
        "text": "健康食品",
        "old_intent": "cooking_recipe",
        "reason_category": "ambiguous_utterance",
        "reason": "概念词而非菜谱请求，脱离上下文无法稳定归到 cooking_recipe。",
    },
    {
        "text": "香气",
        "old_intent": "cooking_recipe",
        "reason_category": "annotation_noise",
        "reason": "属性词不构成有效做饭任务，保留会引入标注噪声。",
    },
    {
        "text": "愉悦的",
        "old_intent": "cooking_recipe",
        "reason_category": "annotation_noise",
        "reason": "情感形容词与菜谱任务无直接关系，属于噪声监督。",
    },
    {
        "text": "好食物",
        "old_intent": "cooking_recipe",
        "reason_category": "annotation_noise",
        "reason": "泛化评价词，没有明确的食谱或烹饪请求。",
    },
    {
        "text": "鸡肉",
        "old_intent": "cooking_recipe",
        "reason_category": "ambiguous_utterance",
        "reason": "食材名过短，既可指菜谱也可指点餐或话题，不适合强监督。",
    },
    {
        "text": "牛肉",
        "old_intent": "cooking_recipe",
        "reason_category": "ambiguous_utterance",
        "reason": "食材名过短，缺少动作和任务目标。",
    },
    {
        "text": "上一頁",
        "old_intent": "play_podcasts",
        "reason_category": "media_boundary_conflict",
        "reason": "这是跨媒体通用导航控制词，没有播客对象锚点。",
    },
    {
        "text": "下一个",
        "old_intent": "play_podcasts",
        "reason_category": "media_boundary_conflict",
        "reason": "通用播放控制词，单独作为播客监督会污染媒体边界。",
    },
    {
        "text": "跳过",
        "old_intent": "play_podcasts",
        "reason_category": "media_boundary_conflict",
        "reason": "通用媒体控制词，缺少“播客/这一集”等对象约束。",
    },
    {
        "text": "开始播客",
        "old_intent": "play_podcasts",
        "reason_category": "media_boundary_conflict",
        "reason": "表达过泛，没有节目名或集数信息，训练价值弱。",
    },
    {
        "text": "播放播客",
        "old_intent": "play_podcasts",
        "reason_category": "media_boundary_conflict",
        "reason": "泛化触发语过短，会把播客类学成媒体控制总类。",
    },
    {
        "text": "下一集",
        "old_intent": "play_podcasts",
        "reason_category": "media_boundary_conflict",
        "reason": "跨媒体通用集数跳转语，不应单独作为播客类强监督。",
    },
    {
        "text": "最爱的播客",
        "old_intent": "play_podcasts",
        "reason_category": "ambiguous_utterance",
        "reason": "缺少动作词，像内容名词短语而不是完整播放请求。",
    },
    {
        "text": "请开始播客",
        "old_intent": "play_podcasts",
        "reason_category": "media_boundary_conflict",
        "reason": "泛控制语，缺少节目或集数对象，不利于学出清晰媒体边界。",
    },
    {
        "text": "火车",
        "old_intent": "play_podcasts",
        "reason_category": "ambiguous_utterance",
        "reason": "单词级主题词，无法区分播客主题、音乐主题或一般话题。",
    },
    {
        "text": "传奇之声",
        "old_intent": "play_podcasts",
        "reason_category": "ambiguous_utterance",
        "reason": "内容名词但缺少载体信息，无法稳定映射到播客。",
    },
    {
        "text": "心理 fm",
        "old_intent": "play_podcasts",
        "reason_category": "media_boundary_conflict",
        "reason": "带有频道特征但缺少播放动作，且可能与电台/音频节目重叠。",
    },
    {
        "text": "转发这个",
        "old_intent": "play_podcasts",
        "reason_category": "annotation_noise",
        "reason": "更像分享/社交动作，不是播客播放请求。",
    },
]

RELABEL_RULES = []

ADDITIONS = [
    {
        "text": "怎么做无麸质披萨",
        "intent": "cooking_recipe",
        "reason_category": "task_boundary_conflict",
        "reason": "补充明确的菜谱请求，与菜单搜索类句式形成对比。",
    },
    {
        "text": "披萨怎么烤更脆",
        "intent": "cooking_recipe",
        "reason_category": "task_boundary_conflict",
        "reason": "补充烹饪技巧型请求，强化 cooking_recipe 边界。",
    },
    {
        "text": "帮我找无麸质菜单",
        "intent": "takeaway_order",
        "reason_category": "task_boundary_conflict",
        "reason": "补充菜单/点餐检索请求，避免被学成菜谱查询。",
    },
    {
        "text": "从必胜客点个披萨",
        "intent": "takeaway_order",
        "reason_category": "task_boundary_conflict",
        "reason": "补充餐馆点餐请求，与披萨做法类句式形成清晰对比。",
    },
    {
        "text": "播放这档播客的最新一集",
        "intent": "play_podcasts",
        "reason_category": "media_boundary_conflict",
        "reason": "补充带有“播客+集数”双锚点的标准播客播放请求。",
    },
    {
        "text": "继续播放我上次听的播客",
        "intent": "play_podcasts",
        "reason_category": "media_boundary_conflict",
        "reason": "补充播客续播请求，减少与有声书和音乐的混淆。",
    },
    {
        "text": "把这集播客倒带三十秒",
        "intent": "play_podcasts",
        "reason_category": "media_boundary_conflict",
        "reason": "补充带播客对象锚点的控制请求，避免倒带类表达落到 music_settings。",
    },
    {
        "text": "播放有声书最新章节",
        "intent": "play_audiobook",
        "reason_category": "media_boundary_conflict",
        "reason": "补充有声书对比样本，区分播客与 audiobook。",
    },
    {
        "text": "打开单曲循环",
        "intent": "music_settings",
        "reason_category": "media_boundary_conflict",
        "reason": "补充音乐设置对比样本，区分播客播放与媒体设置类请求。",
    },
]

SKIPPED = [
    {
        "text": "保健食品",
        "reason_category": "ambiguous_utterance",
        "reason": "只有主题词，没有明确做饭或点餐动作，本轮不进入强监督。",
    },
    {
        "text": "夸脱",
        "reason_category": "ambiguous_utterance",
        "reason": "单位词脱离上下文无法稳定映射到菜谱任务。",
    },
    {
        "text": "收藏夹",
        "reason_category": "ambiguous_utterance",
        "reason": "缺少媒体载体与动作，可能属于音乐、播客或列表查询。",
    },
    {
        "text": "首事你应该知道的事情",
        "reason_category": "annotation_noise",
        "reason": "文本质量较差，是否为播客节目名需要二审，本轮不直接训练。",
    },
    {
        "text": "更多更清晰和以主题为导向",
        "reason_category": "annotation_noise",
        "reason": "更像评价性短语，不是稳定的播客播放请求。",
    },
]

DISPUTED_CASE_DECISIONS = [
    {
        "index": 134,
        "suggested_label": "general_quirky",
        "affected_intents": "cooking_recipe|general_quirky",
        "dispute_type": "ambiguous_utterance",
        "reviewer_decision": "needs_second_review",
        "rationale": "“保健食品”只有主题词，没有明确食谱或做饭动作，单句难以稳定落到 cooking_recipe。",
        "confidence": "medium",
        "notes": "训练集通过删除同类低信息 food 词样本收紧边界，不复制验证原句。",
    },
    {
        "index": 1168,
        "suggested_label": "general_quirky",
        "affected_intents": "cooking_recipe|qa_definition|general_quirky",
        "dispute_type": "annotation_noise",
        "reviewer_decision": "prefer_model",
        "rationale": "“最性感的”不构成稳定的菜谱请求，official label 更像噪声。",
        "confidence": "high",
        "notes": "训练集不新增对应样本，只记录为标注噪声证据。",
    },
    {
        "index": 1169,
        "suggested_label": "cooking_recipe",
        "affected_intents": "cooking_recipe|takeaway_order",
        "dispute_type": "task_boundary_conflict",
        "reviewer_decision": "needs_second_review",
        "rationale": "“披萨松脆的”更接近烹饪口感或做法技巧，但表达过短，和点餐类边界仍不稳定。",
        "confidence": "low",
        "notes": "训练集通过新增“披萨怎么烤更脆”这类规范句补边界，不复制验证原句。",
    },
    {
        "index": 1176,
        "suggested_label": "general_quirky",
        "affected_intents": "cooking_recipe|qa_factoid|general_quirky",
        "dispute_type": "ambiguous_utterance",
        "reviewer_decision": "needs_second_review",
        "rationale": "“夸脱”是单位词，脱离上下文时不能稳定判定为菜谱任务。",
        "confidence": "high",
        "notes": "训练集只删除类似低信息样本，不直接引入该验证句。",
    },
    {
        "index": 1181,
        "suggested_label": "takeaway_order",
        "affected_intents": "cooking_recipe|takeaway_order",
        "dispute_type": "task_boundary_conflict",
        "reviewer_decision": "prefer_model",
        "rationale": "“搜索无麸质菜单”核心是菜单检索/点餐场景，不是询问做法或食谱。",
        "confidence": "high",
        "notes": "训练集新增“帮我找无麸质菜单”对比样本，不复制验证原句。",
    },
    {
        "index": 1193,
        "suggested_label": "general_quirky",
        "affected_intents": "cooking_recipe|social_post|general_quirky",
        "dispute_type": "annotation_noise",
        "reviewer_decision": "prefer_model",
        "rationale": "“没有更多评论”不是菜谱任务，official label 明显可疑。",
        "confidence": "high",
        "notes": "训练集通过清理 cooking_recipe 噪声短句收紧边界。",
    },
    {
        "index": 1352,
        "suggested_label": "general_quirky",
        "affected_intents": "play_podcasts|lists_query|general_quirky",
        "dispute_type": "ambiguous_utterance",
        "reviewer_decision": "prefer_model",
        "rationale": "“收藏夹”缺少媒体载体与动作，不能稳定指向播客。",
        "confidence": "high",
        "notes": "训练集不复制该句，只清理同类低信息媒体短语。",
    },
    {
        "index": 1359,
        "suggested_label": "play_podcasts",
        "affected_intents": "play_podcasts|play_audiobook",
        "dispute_type": "media_boundary_conflict",
        "reviewer_decision": "needs_second_review",
        "rationale": "句子带有播放动作，但内容名“声行漫步”是否稳定属于播客需要二审确认。",
        "confidence": "medium",
        "notes": "训练集通过新增明确含“播客/一集”的规范句补边界，不复制原句。",
    },
    {
        "index": 1362,
        "suggested_label": "general_quirky",
        "affected_intents": "play_podcasts|general_quirky",
        "dispute_type": "annotation_noise",
        "reviewer_decision": "needs_second_review",
        "rationale": "文本质量较差，像节目名残片或识别噪声，难以稳定作为播客请求监督。",
        "confidence": "medium",
        "notes": "记录为二审样本，本轮不直接反哺训练。",
    },
    {
        "index": 1366,
        "suggested_label": "music_settings",
        "affected_intents": "play_podcasts|music_settings",
        "dispute_type": "media_boundary_conflict",
        "reviewer_decision": "prefer_model",
        "rationale": "“倒带按钮”更像通用媒体控制/设置表达，不应强标为播客播放。",
        "confidence": "high",
        "notes": "训练集新增带播客对象锚点的倒带句式，而不是复制验证短语。",
    },
    {
        "index": 1371,
        "suggested_label": "general_quirky",
        "affected_intents": "play_podcasts|general_quirky",
        "dispute_type": "annotation_noise",
        "reviewer_decision": "prefer_model",
        "rationale": "“更多更清晰和以主题为导向”是评价性描述，不是稳定的播客播放请求。",
        "confidence": "high",
        "notes": "训练集不直接用这类句子监督，避免污染播客边界。",
    },
    {
        "index": 1372,
        "suggested_label": "play_music",
        "affected_intents": "play_podcasts|play_music",
        "dispute_type": "media_boundary_conflict",
        "reviewer_decision": "prefer_model",
        "rationale": "“五月天”单独出现时更常指歌手/乐队，不应默认为播客。",
        "confidence": "high",
        "notes": "训练集中已有充足 play_music 对应样本，不需要复制验证句。",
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
        "task_boundary_conflict": {"relabeled": [], "added": [], "removed": [], "skipped": []},
        "media_boundary_conflict": {"relabeled": [], "added": [], "removed": [], "skipped": []},
        "ambiguous_utterance": {"relabeled": [], "added": [], "removed": [], "skipped": []},
        "annotation_noise": {"relabeled": [], "added": [], "removed": [], "skipped": []},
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
        "train_optimization_by_cause": grouped,
        "analysis": {
            "source_bad_case_file": str(BAD_CASE_PATH),
            "disputed_validation_cases": str(DISPUTED_CSV_PATH),
            "disputed_validation_rule": "仅保留 official_label 可疑或需要二审的验证样本；能通过训练集归因优化解决的错误，优先优化训练集，但不直接复制 validation 原句或其轻微改写。",
        },
    }
    with MANIFEST_PATH.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def flatten_bad_cases() -> Dict[int, Dict]:
    payload = json.loads(BAD_CASE_PATH.read_text(encoding="utf-8"))
    flat: Dict[int, Dict] = {}
    for items in payload.values():
        for item in items:
            flat[item["index"]] = item
    return flat


def write_disputed_csv() -> None:
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    bad_case_map = flatten_bad_cases()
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
