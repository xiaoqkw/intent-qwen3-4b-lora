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
BAD_CASE_PATH = PROJECT_ROOT / "eval" / "intent_eval_validation" / "bad_case" / "knowledge.json"
BACKUP_DIR = PROJECT_ROOT / "data" / "processed" / "backups" / "knowledge_cleanup_20260506"
BACKUP_TRAIN_PATH = BACKUP_DIR / "train.jsonl"
MANIFEST_PATH = BACKUP_DIR / "knowledge_cleanup_manifest.json"
ANALYSIS_DIR = PROJECT_ROOT / "analysis"
DISPUTED_CSV_PATH = ANALYSIS_DIR / "disputed_validation_cases_knowledge.csv"

REMOVE_RULES = [
    {
        "text": "告诉我",
        "old_intent": "news_query",
        "reason_category": "ambiguous_utterance",
        "reason": "单句缺少主题与任务对象，会把新闻查询边界拉向无语义短句。",
    },
    {
        "text": "什么是最新的",
        "old_intent": "news_query",
        "reason_category": "ambiguous_utterance",
        "reason": "缺少领域与事件主题，无法稳定判断为新闻查询。",
    },
    {
        "text": "告诉我发生了什么",
        "old_intent": "news_query",
        "reason_category": "ambiguous_utterance",
        "reason": "缺少地点、主题和时间范围，既可作新闻追问，也可作闲聊追问。",
    },
    {
        "text": "告诉我一些关于",
        "old_intent": "qa_factoid",
        "reason_category": "ambiguous_utterance",
        "reason": "问句残缺，缺少知识对象，不适合作为 factoid 监督样本。",
    },
    {
        "text": "你应该知道",
        "old_intent": "qa_factoid",
        "reason_category": "ambiguous_utterance",
        "reason": "陈述式残缺输入，没有明确的知识查询目标。",
    },
    {
        "text": "地方在哪里",
        "old_intent": "qa_factoid",
        "reason_category": "ambiguous_utterance",
        "reason": "指代缺失，无法稳定映射到具体知识查询类别。",
    },
]

RELABEL_RULES = [
    {
        "text": "告诉我马龙是谁",
        "old_intent": "news_query",
        "new_intent": "qa_factoid",
        "reason_category": "temporal_boundary_conflict",
        "reason": "这是静态人物身份查询，不应被新闻类时间触发词吸走。",
    },
    {
        "text": "告诉我一个有趣的事实",
        "old_intent": "general_quirky",
        "new_intent": "qa_factoid",
        "reason_category": "fallback_absorption",
        "reason": "明确请求事实型知识内容，属于 qa_factoid，而不是兜底闲聊。",
    },
    {
        "text": "请解释一下什么是中国文化",
        "old_intent": "general_quirky",
        "new_intent": "qa_definition",
        "reason_category": "fallback_absorption",
        "reason": "句式明确为定义/解释请求，应落到 qa_definition。",
    },
]

ADDITIONS = [
    {
        "text": "现在世界杯积分榜谁领先",
        "intent": "news_query",
        "reason_category": "temporal_boundary_conflict",
        "reason": "补充动态近况型新闻查询，强化“现在/领先”模式的时效边界。",
    },
    {
        "text": "这周科技圈有什么新动态",
        "intent": "news_query",
        "reason_category": "temporal_boundary_conflict",
        "reason": "补充时间锚点明确的动态事件查询，避免被压到 qa_factoid。",
    },
    {
        "text": "爱因斯坦是谁",
        "intent": "qa_factoid",
        "reason_category": "temporal_boundary_conflict",
        "reason": "补充标准静态人物 factoid，与动态近况查询形成对比。",
    },
    {
        "text": "介绍一下屠呦呦的主要贡献",
        "intent": "qa_factoid",
        "reason_category": "temporal_boundary_conflict",
        "reason": "补充人物知识介绍类样本，稳定静态知识问答边界。",
    },
    {
        "text": "什么是板块构造学说",
        "intent": "qa_definition",
        "reason_category": "knowledge_subtype_conflict",
        "reason": "补充标准定义句式，避免全部落入 qa_factoid。",
    },
    {
        "text": "欧元兑人民币汇率是多少",
        "intent": "qa_currency",
        "reason_category": "knowledge_subtype_conflict",
        "reason": "补充汇率查询样本，强化 qa_currency 与 qa_factoid 的边界。",
    },
    {
        "text": "计算 sinx 在零到 pi 之间的定积分",
        "intent": "qa_maths",
        "reason_category": "knowledge_subtype_conflict",
        "reason": "补充数学计算请求，避免复杂计算问句被放入 qa_factoid。",
    },
    {
        "text": "给我讲讲华罗庚的生平",
        "intent": "qa_factoid",
        "reason_category": "fallback_absorption",
        "reason": "补充人物生平知识请求，减少 general_quirky 对知识问句的吸附。",
    },
    {
        "text": "为什么海水是咸的",
        "intent": "qa_factoid",
        "reason_category": "fallback_absorption",
        "reason": "补充解释型知识问答，避免被兜底类吸走。",
    },
    {
        "text": "解释一下重力为什么会让物体下落",
        "intent": "qa_factoid",
        "reason_category": "fallback_absorption",
        "reason": "补充因果解释型知识问答，覆盖当前 fallback 错误模式。",
    },
]

SKIPPED = [
    {
        "text": "谷歌助手",
        "reason_category": "ambiguous_utterance",
        "reason": "单词级输入，缺少足够语义信息，本轮不进入知识专项监督。",
    },
    {
        "text": "请打开标题",
        "reason_category": "annotation_noise",
        "reason": "更像播放/打开类操作指令，和 news_query 的 ontology 边界不稳定，本轮不据此改动训练集。",
    },
    {
        "text": "国际贸易和商业市场",
        "reason_category": "ambiguous_utterance",
        "reason": "主题词堆叠但无明确任务目标，保留为争议样本，不进入训练修复。",
    },
    {
        "text": "一个也没有",
        "reason_category": "ambiguous_utterance",
        "reason": "强依赖上下文，没有上文时不能稳定映射到知识类意图。",
    },
    {
        "text": "世界",
        "reason_category": "ambiguous_utterance",
        "reason": "单词级输入，无法区分新闻主题、知识主题或闲聊触发。",
    },
]

DISPUTED_CASE_DECISIONS = [
    {
        "index": 116,
        "suggested_label": "play_podcasts",
        "affected_intents": "news_query|play_podcasts",
        "dispute_type": "annotation_noise",
        "reviewer_decision": "needs_second_review",
        "rationale": "“请打开标题”更像打开/播放类操作，不是稳定的新闻查询表达。",
        "confidence": "medium",
        "notes": "不直接复制验证句子，训练集只通过删除低信息 news_query 样本来收紧边界。",
    },
    {
        "index": 123,
        "suggested_label": "general_quirky",
        "affected_intents": "news_query|general_quirky",
        "dispute_type": "ambiguous_utterance",
        "reviewer_decision": "prefer_model",
        "rationale": "“谷歌助手”只有设备/唤醒词，没有明确新闻任务，落到 general_quirky 更稳妥。",
        "confidence": "high",
        "notes": "训练集不复制该句，只记录为低信息输入应避免进入强监督。",
    },
    {
        "index": 278,
        "suggested_label": "general_quirky",
        "affected_intents": "news_query|email_query|general_quirky",
        "dispute_type": "ambiguous_utterance",
        "reviewer_decision": "needs_second_review",
        "rationale": "“把消息告诉我”缺少消息来源和类型，可指新闻、邮件或泛化提醒，单句无法稳定判定。",
        "confidence": "medium",
        "notes": "训练集通过删除同类低信息 news_query 样本收紧边界。",
    },
    {
        "index": 302,
        "suggested_label": "email_query",
        "affected_intents": "news_query|email_query",
        "dispute_type": "annotation_noise",
        "reviewer_decision": "needs_second_review",
        "rationale": "“新供应商那边有任何进展吗”更像工作沟通/收件箱状态查询，不是稳定的公开新闻查询。",
        "confidence": "medium",
        "notes": "本轮不在训练集直接造同句，避免把业务上下文句硬压到单一标签。",
    },
    {
        "index": 303,
        "suggested_label": "general_quirky",
        "affected_intents": "news_query|general_quirky",
        "dispute_type": "ambiguous_utterance",
        "reviewer_decision": "prefer_model",
        "rationale": "“空格有什么新奇之处”主题和任务都不清晰，强标成新闻查询会污染边界。",
        "confidence": "medium",
        "notes": "训练集不复制该句，只保留为知识边界争议样本。",
    },
    {
        "index": 344,
        "suggested_label": "social_query",
        "affected_intents": "news_query|social_query",
        "dispute_type": "knowledge_subtype_conflict",
        "reviewer_decision": "prefer_model",
        "rationale": "句子关注的是抖音平台上的新闻视频，核心对象是社交平台内容而非泛新闻本体。",
        "confidence": "high",
        "notes": "训练集通过新增知识子类对比样本来减少新闻类过宽吸附。",
    },
    {
        "index": 519,
        "suggested_label": "news_query",
        "affected_intents": "news_query|qa_factoid",
        "dispute_type": "temporal_boundary_conflict",
        "reviewer_decision": "needs_second_review",
        "rationale": "“更新……的信息”带有明显动态近况色彩，但对象表达又接近人物/实体资料，边界仍需二审。",
        "confidence": "low",
        "notes": "本轮只补动态近况 vs 静态人物知识的对比样本。",
    },
    {
        "index": 573,
        "suggested_label": "news_query",
        "affected_intents": "news_query|weather_query",
        "dispute_type": "annotation_noise",
        "reviewer_decision": "needs_second_review",
        "rationale": "“台风的最新消息”既可作天气灾害资讯，也可作天气查询，取决于 ontology 是否把灾害进展吸收到 weather_query。",
        "confidence": "low",
        "notes": "本轮不直接改 weather/news 口径，只记录为二审样本。",
    },
    {
        "index": 619,
        "suggested_label": "play_radio",
        "affected_intents": "news_query|play_radio",
        "dispute_type": "annotation_noise",
        "reviewer_decision": "prefer_model",
        "rationale": "“看中央电视台直播”是明确的媒体播放请求，不应标成新闻查询。",
        "confidence": "high",
        "notes": "训练集不复制该句，只通过删除低信息 news_query 样本减少跨类干扰。",
    },
    {
        "index": 698,
        "suggested_label": "general_quirky",
        "affected_intents": "news_query|general_quirky",
        "dispute_type": "ambiguous_utterance",
        "reviewer_decision": "prefer_model",
        "rationale": "“国际贸易和商业市场”只有主题词，没有动作和查询目标，作为 general_quirky 更稳妥。",
        "confidence": "high",
        "notes": "训练集只记录为 skipped，不把该验证句复制进训练集。",
    },
    {
        "index": 928,
        "suggested_label": "calendar_query",
        "affected_intents": "news_query|calendar_query",
        "dispute_type": "annotation_noise",
        "reviewer_decision": "needs_second_review",
        "rationale": "给定日期区间但缺少事件主题，既可作日历回顾，也可作新闻回顾，边界不稳定。",
        "confidence": "low",
        "notes": "本轮不根据该句直接补样，只保留为二审案例。",
    },
    {
        "index": 557,
        "suggested_label": "datetime_query",
        "affected_intents": "qa_factoid|datetime_query",
        "dispute_type": "knowledge_subtype_conflict",
        "reviewer_decision": "prefer_model",
        "rationale": "“什么时候日落”是标准时间信息查询，更接近 datetime_query 而不是泛 factoid。",
        "confidence": "high",
        "notes": "训练集通过新增知识子类对比样本强化专属子类边界。",
    },
    {
        "index": 1548,
        "suggested_label": "qa_maths",
        "affected_intents": "qa_factoid|qa_maths|general_quirky",
        "dispute_type": "knowledge_subtype_conflict",
        "reviewer_decision": "needs_second_review",
        "rationale": "句子表达有噪声，但核心仍是计算类任务；是否落 qa_maths 取决于数学子类口径是否覆盖这类不自然表达。",
        "confidence": "low",
        "notes": "本轮通过新增规范 qa_maths 样本补边界，不直接复制验证句。",
    },
    {
        "index": 1562,
        "suggested_label": "general_quirky",
        "affected_intents": "qa_factoid|general_quirky",
        "dispute_type": "annotation_noise",
        "reviewer_decision": "prefer_model",
        "rationale": "这是主观比较和观点生成请求，不是稳定的事实问答。",
        "confidence": "high",
        "notes": "训练集通过把明确知识问句从 general_quirky 中转正，减少兜底类的混杂边界。",
    },
    {
        "index": 1570,
        "suggested_label": "news_query",
        "affected_intents": "qa_factoid|news_query|general_quirky",
        "dispute_type": "temporal_boundary_conflict",
        "reviewer_decision": "needs_second_review",
        "rationale": "“下一部电影”带未来/近况信息，和静态人物资料类 factoid 的边界不稳定。",
        "confidence": "medium",
        "notes": "本轮只补动态近况 vs 静态资料的对比样本，不直接复制该句。",
    },
    {
        "index": 1571,
        "suggested_label": "general_quirky",
        "affected_intents": "qa_factoid|lists_remove|general_quirky",
        "dispute_type": "ambiguous_utterance",
        "reviewer_decision": "needs_second_review",
        "rationale": "“一个也没有”完全依赖上文，没有对话上下文时无法做稳定单标签判断。",
        "confidence": "high",
        "notes": "训练集会删除同类型残缺样本，但不会引入这条验证语句。",
    },
    {
        "index": 1589,
        "suggested_label": "general_quirky",
        "affected_intents": "qa_factoid|general_quirky",
        "dispute_type": "annotation_noise",
        "reviewer_decision": "prefer_model",
        "rationale": "这更像元指令或题目说明文本，不是稳定的知识问句。",
        "confidence": "high",
        "notes": "训练集只通过清理残缺/非任务型 factoid 样本来修复边界。",
    },
    {
        "index": 1602,
        "suggested_label": "news_query",
        "affected_intents": "qa_factoid|news_query",
        "dispute_type": "temporal_boundary_conflict",
        "reviewer_decision": "prefer_model",
        "rationale": "支持率是明显动态时效信息，更接近新闻近况查询而不是静态事实。",
        "confidence": "high",
        "notes": "训练集新增动态时效类 news_query 与静态人物 factoid 的对比样本。",
    },
    {
        "index": 1664,
        "suggested_label": "qa_currency",
        "affected_intents": "qa_factoid|qa_currency",
        "dispute_type": "knowledge_subtype_conflict",
        "reviewer_decision": "prefer_model",
        "rationale": "汇率查询已有专门子类，继续放在 qa_factoid 会稀释细粒度边界。",
        "confidence": "high",
        "notes": "训练集新增规范 qa_currency 样本，但不复制验证原句。",
    },
    {
        "index": 1672,
        "suggested_label": "qa_definition",
        "affected_intents": "qa_factoid|qa_definition",
        "dispute_type": "knowledge_subtype_conflict",
        "reviewer_decision": "prefer_model",
        "rationale": "“什么是峡湾”是标准定义问句，应优先归到 qa_definition。",
        "confidence": "high",
        "notes": "训练集新增其他定义型样本，而不是直接复刻这条验证句。",
    },
    {
        "index": 1681,
        "suggested_label": "qa_definition",
        "affected_intents": "qa_factoid|qa_definition",
        "dispute_type": "knowledge_subtype_conflict",
        "reviewer_decision": "prefer_model",
        "rationale": "“什么是百慕大三角”是典型概念定义查询。",
        "confidence": "high",
        "notes": "通过新增定义句式训练数据强化 qa_definition 边界。",
    },
    {
        "index": 1687,
        "suggested_label": "qa_definition",
        "affected_intents": "qa_factoid|qa_definition",
        "dispute_type": "knowledge_subtype_conflict",
        "reviewer_decision": "prefer_model",
        "rationale": "句子询问某物属于哪一类，本质上仍是定义/归类查询。",
        "confidence": "high",
        "notes": "训练集通过新增定义类样本而不是复制验证句来修复。",
    },
    {
        "index": 1716,
        "suggested_label": "news_query",
        "affected_intents": "qa_factoid|news_query",
        "dispute_type": "temporal_boundary_conflict",
        "reviewer_decision": "prefer_model",
        "rationale": "“当前的政治”明显指向时事近况而不是静态政治知识。",
        "confidence": "medium",
        "notes": "训练集新增带“当前/这周/最近”的 news_query 样本强化时效边界。",
    },
    {
        "index": 1721,
        "suggested_label": "music_query",
        "affected_intents": "qa_factoid|music_query",
        "dispute_type": "knowledge_subtype_conflict",
        "reviewer_decision": "prefer_model",
        "rationale": "是否在录制新专辑属于音乐作品/艺人动态查询，落在 music_query 更细致。",
        "confidence": "medium",
        "notes": "本轮不直接新增音乐领域样本，只记录为知识子类冲突证据。",
    },
    {
        "index": 1782,
        "suggested_label": "news_query",
        "affected_intents": "qa_factoid|news_query",
        "dispute_type": "temporal_boundary_conflict",
        "reviewer_decision": "prefer_model",
        "rationale": "“这周特朗普在做什么”带有明确时间锚点，是典型动态近况查询。",
        "confidence": "high",
        "notes": "训练集新增“这周/现在”模式的 news_query 对比样本。",
    },
    {
        "index": 1791,
        "suggested_label": "general_quirky",
        "affected_intents": "qa_factoid|news_query|general_quirky",
        "dispute_type": "ambiguous_utterance",
        "reviewer_decision": "prefer_model",
        "rationale": "“世界”只有主题词，没有任务动作，强行归知识或新闻都会污染标签边界。",
        "confidence": "high",
        "notes": "训练集只删除同类型低信息样本，不复制该验证条目。",
    },
    {
        "index": 1800,
        "suggested_label": "qa_maths",
        "affected_intents": "qa_factoid|qa_maths",
        "dispute_type": "knowledge_subtype_conflict",
        "reviewer_decision": "prefer_model",
        "rationale": "积分计算已有专门数学子类，继续放入 qa_factoid 会弱化子类边界。",
        "confidence": "high",
        "notes": "训练集新增其他规范数学计算样本，而不是复制原句。",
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
        "temporal_boundary_conflict": {"relabeled": [], "added": [], "removed": [], "skipped": []},
        "knowledge_subtype_conflict": {"relabeled": [], "added": [], "removed": [], "skipped": []},
        "fallback_absorption": {"relabeled": [], "added": [], "removed": [], "skipped": []},
        "ambiguous_utterance": {"relabeled": [], "added": [], "removed": [], "skipped": []},
        "annotation_noise": {"relabeled": [], "added": [], "removed": [], "skipped": []},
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
