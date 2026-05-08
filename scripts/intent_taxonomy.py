from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable


CLARIFICATION_INTENT = "__NEED_CLARIFICATION__"
CLARIFICATION_ROUTE = "ClarificationSkill"
CLARIFICATION_ACTION = "ask_user_to_clarify"

INTENT_TO_DOMAIN: Dict[str, str] = {
    "alarm_query": "alarm",
    "alarm_remove": "alarm",
    "alarm_set": "alarm",
    "audio_volume_down": "media",
    "audio_volume_mute": "media",
    "audio_volume_other": "media",
    "audio_volume_up": "media",
    "calendar_query": "calendar",
    "calendar_remove": "calendar",
    "calendar_set": "calendar",
    "cooking_query": "qa",
    "cooking_recipe": "qa",
    "datetime_convert": "calendar",
    "datetime_query": "calendar",
    "email_addcontact": "qa",
    "email_query": "qa",
    "email_querycontact": "qa",
    "email_sendemail": "qa",
    "general_greet": "qa",
    "general_joke": "qa",
    "general_quirky": "qa",
    "iot_cleaning": "iot",
    "iot_coffee": "iot",
    "iot_hue_lightchange": "iot",
    "iot_hue_lightdim": "iot",
    "iot_hue_lightoff": "iot",
    "iot_hue_lighton": "iot",
    "iot_hue_lightup": "iot",
    "iot_wemo_off": "iot",
    "iot_wemo_on": "iot",
    "lists_createoradd": "calendar",
    "lists_query": "calendar",
    "lists_remove": "calendar",
    "music_dislikeness": "media",
    "music_likeness": "media",
    "music_query": "media",
    "music_settings": "media",
    "news_query": "qa",
    "play_audiobook": "media",
    "play_game": "media",
    "play_music": "media",
    "play_podcasts": "media",
    "play_radio": "media",
    "qa_currency": "qa",
    "qa_definition": "qa",
    "qa_factoid": "qa",
    "qa_maths": "qa",
    "qa_stock": "qa",
    "recommendation_events": "qa",
    "recommendation_locations": "qa",
    "recommendation_movies": "qa",
    "social_post": "qa",
    "social_query": "qa",
    "takeaway_order": "takeaway",
    "takeaway_query": "takeaway",
    "transport_query": "transport",
    "transport_taxi": "transport",
    "transport_ticket": "transport",
    "transport_traffic": "transport",
    "weather_query": "weather",
    CLARIFICATION_INTENT: "unknown",
}

HIGH_RISK_INTENTS = {
    "general_quirky",
    "calendar_query",
    "qa_factoid",
    "news_query",
    "recommendation_locations",
    "takeaway_order",
}

AMBIGUITY_GROUPS: Dict[str, set[str]] = {
    "calendar_boundary": {
        "calendar_query",
        "calendar_set",
        "lists_query",
        "lists_createoradd",
    },
    "takeaway_boundary": {
        "takeaway_order",
        "takeaway_query",
    },
    "knowledge_boundary": {
        "general_quirky",
        "qa_factoid",
        "news_query",
        "qa_definition",
    },
    "location_boundary": {
        "recommendation_locations",
        "transport_query",
        "takeaway_query",
    },
}

HIGH_RISK_AMBIGUITY_GROUPS = {
    "calendar_boundary",
    "takeaway_boundary",
    "knowledge_boundary",
    "location_boundary",
}

AMBIGUITY_PATTERNS: Dict[str, list[dict[str, str]]] = {
    "calendar_boundary": [
        {"pattern": "什么时候", "group": "calendar_boundary", "note": "time-style scheduling ambiguity"},
        {"pattern": "计划", "group": "calendar_boundary", "note": "plan phrasing often overlaps with create/query"},
        {"pattern": "清单", "group": "calendar_boundary", "note": "list vs calendar boundary"},
        {"pattern": "安排", "group": "calendar_boundary", "note": "schedule wording"},
    ],
    "takeaway_boundary": [
        {"pattern": "能不能点外卖", "group": "takeaway_boundary", "note": "order vs availability"},
        {"pattern": "外送", "group": "takeaway_boundary", "note": "delivery browse vs order"},
        {"pattern": "点外卖", "group": "takeaway_boundary", "note": "order phrasing"},
    ],
    "knowledge_boundary": [
        {"pattern": "发生了什么", "group": "knowledge_boundary", "note": "news vs quirky/qa ambiguity"},
        {"pattern": "是什么时候", "group": "knowledge_boundary", "note": "fact vs calendar ambiguity"},
        {"pattern": "告诉我", "group": "knowledge_boundary", "note": "open factual/quirky phrasing"},
    ],
    "location_boundary": [
        {"pattern": "附近有什么", "group": "location_boundary", "note": "location recommendation ambiguity"},
        {"pattern": "最近的", "group": "location_boundary", "note": "nearby place query"},
    ],
}


def build_intent_to_ambiguity_groups(groups: Dict[str, Iterable[str]]) -> Dict[str, set[str]]:
    mapping: dict[str, set[str]] = defaultdict(set)
    for group_name, intents in groups.items():
        for intent in intents:
            mapping[intent].add(group_name)
    return dict(mapping)


INTENT_TO_AMBIGUITY_GROUPS = build_intent_to_ambiguity_groups(AMBIGUITY_GROUPS)
