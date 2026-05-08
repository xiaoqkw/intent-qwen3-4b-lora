from __future__ import annotations

from typing import Any

from intent_taxonomy import (
    AMBIGUITY_PATTERNS,
    CLARIFICATION_INTENT,
    HIGH_RISK_AMBIGUITY_GROUPS,
    HIGH_RISK_INTENTS,
    INTENT_TO_AMBIGUITY_GROUPS,
)


def normalize_text(text: str) -> str:
    return "".join(text.strip().lower().split())


def match_pattern_groups(text: str) -> set[str]:
    normalized = normalize_text(text)
    matched: set[str] = set()
    for group_name, rules in AMBIGUITY_PATTERNS.items():
        for rule in rules:
            if normalize_text(rule["pattern"]) in normalized:
                matched.add(group_name)
                break
    return matched


def intent_groups(intent: str) -> set[str]:
    return set(INTENT_TO_AMBIGUITY_GROUPS.get(intent, set()))


def build_rule_signals(
    text: str,
    top1_intent: str,
    top2_intent: str,
    top1_confidence: float,
    top2_confidence: float,
) -> dict[str, Any]:
    top1_groups = intent_groups(top1_intent)
    top2_groups = intent_groups(top2_intent)
    pattern_groups = match_pattern_groups(text)
    union_groups = top1_groups | top2_groups
    intersection_groups = top1_groups & top2_groups
    matched_rule_groups = intersection_groups & pattern_groups
    return {
        "top1_intent": top1_intent,
        "top2_intent": top2_intent,
        "top1_confidence": top1_confidence,
        "top2_confidence": top2_confidence,
        "top2_margin": top1_confidence - top2_confidence,
        "top1_groups": top1_groups,
        "top2_groups": top2_groups,
        "union_groups": union_groups,
        "intersection_groups": intersection_groups,
        "pattern_groups": pattern_groups,
        "matched_rule_groups": matched_rule_groups,
        "top1_high_risk": top1_intent in HIGH_RISK_INTENTS,
        "top2_high_risk": top2_intent in HIGH_RISK_INTENTS,
    }


def decide_bert_or_clarify(
    signals: dict[str, Any],
    t_base: float,
    t_high: float,
    m_high: float,
    m_clarify: float,
    m_pattern: float,
    m_highrisk_pair: float,
) -> tuple[str, str]:
    top1_conf = float(signals["top1_confidence"])
    top2_margin = float(signals["top2_margin"])
    intersection_groups = set(signals["intersection_groups"])
    matched_rule_groups = set(signals["matched_rule_groups"])
    top1_high_risk = bool(signals["top1_high_risk"])
    top2_high_risk = bool(signals["top2_high_risk"])
    shared_groups = intersection_groups

    if not top1_high_risk and not shared_groups and top1_conf >= t_base:
        return "bert_direct", "base_confident_direct"

    if (top1_high_risk or shared_groups) and top1_conf >= t_high and top2_margin >= m_high and not matched_rule_groups:
        return "bert_direct", "highrisk_confident_direct"

    if matched_rule_groups and top2_margin < m_pattern:
        return "need_clarification", "pattern_based_clarification"

    if shared_groups and top2_margin < m_clarify:
        return "need_clarification", "margin_based_clarification"

    if top1_high_risk and top2_high_risk and top2_margin < m_highrisk_pair:
        return "need_clarification", "highrisk_pair_clarification"

    return "qwen_fallback", "qwen_fallback"


def finalize_with_qwen(
    bert_top1_intent: str,
    qwen_intent: str | None,
) -> tuple[str, str]:
    if qwen_intent is None:
        return "__UNKNOWN_INTENT__", "qwen_parse_failed"
    if qwen_intent == bert_top1_intent:
        return qwen_intent, "qwen_agrees_with_bert"

    bert_groups = intent_groups(bert_top1_intent)
    qwen_groups = intent_groups(qwen_intent)
    shared_high_risk_groups = (bert_groups & qwen_groups) & HIGH_RISK_AMBIGUITY_GROUPS
    if shared_high_risk_groups:
        return CLARIFICATION_INTENT, "qwen_disagreement_clarification"
    return qwen_intent, "qwen_override"
