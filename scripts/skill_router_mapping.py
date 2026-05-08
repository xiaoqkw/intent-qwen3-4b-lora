from __future__ import annotations

from typing import Dict

from intent_taxonomy import (
    CLARIFICATION_ACTION,
    CLARIFICATION_INTENT,
    CLARIFICATION_ROUTE,
    INTENT_TO_DOMAIN,
)


FALLBACK_RESULT = {
    "intent": "__UNKNOWN_INTENT__",
    "domain": "unknown",
    "route": "FallbackSkill",
    "mock_action": "ask_user_to_rephrase",
}

ROUTE_TABLE: Dict[str, Dict[str, str]] = {
    "alarm_query": {"domain": "alarm", "route": "AlarmSkill", "mock_action": "query_alarm"},
    "alarm_remove": {"domain": "alarm", "route": "AlarmSkill", "mock_action": "remove_alarm"},
    "alarm_set": {"domain": "alarm", "route": "AlarmSkill", "mock_action": "create_alarm"},
    "calendar_query": {"domain": "calendar", "route": "CalendarSkill", "mock_action": "query_calendar_event"},
    "calendar_remove": {"domain": "calendar", "route": "CalendarSkill", "mock_action": "remove_calendar_event"},
    "calendar_set": {"domain": "calendar", "route": "CalendarSkill", "mock_action": "create_calendar_event"},
    "iot_cleaning": {"domain": "iot", "route": "SmartHomeSkill", "mock_action": "start_robot_cleaner"},
    "iot_coffee": {"domain": "iot", "route": "SmartHomeSkill", "mock_action": "start_coffee_machine"},
    "iot_hue_lightchange": {"domain": "iot", "route": "SmartHomeSkill", "mock_action": "change_light_color"},
    "iot_hue_lightdim": {"domain": "iot", "route": "SmartHomeSkill", "mock_action": "adjust_light_brightness_down"},
    "iot_hue_lightoff": {"domain": "iot", "route": "SmartHomeSkill", "mock_action": "turn_light_off"},
    "iot_hue_lighton": {"domain": "iot", "route": "SmartHomeSkill", "mock_action": "turn_light_on"},
    "iot_hue_lightup": {"domain": "iot", "route": "SmartHomeSkill", "mock_action": "adjust_light_brightness_up"},
    "iot_wemo_off": {"domain": "iot", "route": "SmartHomeSkill", "mock_action": "turn_switch_off"},
    "iot_wemo_on": {"domain": "iot", "route": "SmartHomeSkill", "mock_action": "turn_switch_on"},
    "audio_volume_down": {"domain": "media", "route": "MediaSkill", "mock_action": "decrease_volume"},
    "audio_volume_mute": {"domain": "media", "route": "MediaSkill", "mock_action": "mute_volume"},
    "audio_volume_other": {"domain": "media", "route": "MediaSkill", "mock_action": "adjust_audio_setting"},
    "audio_volume_up": {"domain": "media", "route": "MediaSkill", "mock_action": "increase_volume"},
    "music_dislikeness": {"domain": "media", "route": "MediaSkill", "mock_action": "dislike_current_track"},
    "music_likeness": {"domain": "media", "route": "MediaSkill", "mock_action": "like_current_track"},
    "music_query": {"domain": "media", "route": "MediaSkill", "mock_action": "query_music_info"},
    "music_settings": {"domain": "media", "route": "MediaSkill", "mock_action": "update_music_setting"},
    "play_audiobook": {"domain": "media", "route": "MediaSkill", "mock_action": "play_audiobook"},
    "play_game": {"domain": "media", "route": "MediaSkill", "mock_action": "launch_game"},
    "play_music": {"domain": "media", "route": "MediaSkill", "mock_action": "play_music_playlist"},
    "play_podcasts": {"domain": "media", "route": "MediaSkill", "mock_action": "play_podcast"},
    "play_radio": {"domain": "media", "route": "MediaSkill", "mock_action": "play_radio_station"},
    "qa_currency": {"domain": "qa", "route": "KnowledgeSkill", "mock_action": "answer_currency_question"},
    "qa_definition": {"domain": "qa", "route": "KnowledgeSkill", "mock_action": "answer_definition_question"},
    "qa_factoid": {"domain": "qa", "route": "KnowledgeSkill", "mock_action": "answer_factoid_question"},
    "qa_maths": {"domain": "qa", "route": "KnowledgeSkill", "mock_action": "answer_math_question"},
    "qa_stock": {"domain": "qa", "route": "KnowledgeSkill", "mock_action": "answer_stock_question"},
    "takeaway_order": {"domain": "takeaway", "route": "TakeawaySkill", "mock_action": "create_takeaway_order"},
    "takeaway_query": {"domain": "takeaway", "route": "TakeawaySkill", "mock_action": "query_takeaway_order"},
    "transport_query": {"domain": "transport", "route": "TransportSkill", "mock_action": "query_transport_schedule"},
    "transport_taxi": {"domain": "transport", "route": "TransportSkill", "mock_action": "book_taxi"},
    "transport_ticket": {"domain": "transport", "route": "TransportSkill", "mock_action": "book_transport_ticket"},
    "transport_traffic": {"domain": "transport", "route": "TransportSkill", "mock_action": "query_traffic_status"},
    "weather_query": {"domain": "weather", "route": "WeatherSkill", "mock_action": "query_weather_forecast"},
    CLARIFICATION_INTENT: {"domain": INTENT_TO_DOMAIN[CLARIFICATION_INTENT], "route": CLARIFICATION_ROUTE, "mock_action": CLARIFICATION_ACTION},
}
