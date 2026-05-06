import argparse
import json
import sys

import requests


SYSTEM_PROMPT = (
    "你是中文语音助手的意图识别模型。"
    "请根据用户输入判断唯一最合适的意图类别。"
    "只输出 JSON，格式为 {\"intent\": \"...\"}，不要输出额外解释。"
)

FALLBACK_RESULT = {
    "intent": "__UNKNOWN_INTENT__",
    "domain": "unknown",
    "route": "FallbackSkill",
    "mock_action": "ask_user_to_rephrase",
}

ROUTE_TABLE = {
    "alarm_query": {
        "domain": "alarm",
        "route": "AlarmSkill",
        "mock_action": "query_alarm",
    },
    "alarm_remove": {
        "domain": "alarm",
        "route": "AlarmSkill",
        "mock_action": "remove_alarm",
    },
    "alarm_set": {
        "domain": "alarm",
        "route": "AlarmSkill",
        "mock_action": "create_alarm",
    },
    "calendar_query": {
        "domain": "calendar",
        "route": "CalendarSkill",
        "mock_action": "query_calendar_event",
    },
    "calendar_remove": {
        "domain": "calendar",
        "route": "CalendarSkill",
        "mock_action": "remove_calendar_event",
    },
    "calendar_set": {
        "domain": "calendar",
        "route": "CalendarSkill",
        "mock_action": "create_calendar_event",
    },
    "iot_cleaning": {
        "domain": "iot",
        "route": "SmartHomeSkill",
        "mock_action": "start_robot_cleaner",
    },
    "iot_coffee": {
        "domain": "iot",
        "route": "SmartHomeSkill",
        "mock_action": "start_coffee_machine",
    },
    "iot_hue_lightchange": {
        "domain": "iot",
        "route": "SmartHomeSkill",
        "mock_action": "change_light_color",
    },
    "iot_hue_lightdim": {
        "domain": "iot",
        "route": "SmartHomeSkill",
        "mock_action": "adjust_light_brightness_down",
    },
    "iot_hue_lightoff": {
        "domain": "iot",
        "route": "SmartHomeSkill",
        "mock_action": "turn_light_off",
    },
    "iot_hue_lighton": {
        "domain": "iot",
        "route": "SmartHomeSkill",
        "mock_action": "turn_light_on",
    },
    "iot_hue_lightup": {
        "domain": "iot",
        "route": "SmartHomeSkill",
        "mock_action": "adjust_light_brightness_up",
    },
    "iot_wemo_off": {
        "domain": "iot",
        "route": "SmartHomeSkill",
        "mock_action": "turn_switch_off",
    },
    "iot_wemo_on": {
        "domain": "iot",
        "route": "SmartHomeSkill",
        "mock_action": "turn_switch_on",
    },
    "audio_volume_down": {
        "domain": "media",
        "route": "MediaSkill",
        "mock_action": "decrease_volume",
    },
    "audio_volume_mute": {
        "domain": "media",
        "route": "MediaSkill",
        "mock_action": "mute_volume",
    },
    "audio_volume_other": {
        "domain": "media",
        "route": "MediaSkill",
        "mock_action": "adjust_audio_setting",
    },
    "audio_volume_up": {
        "domain": "media",
        "route": "MediaSkill",
        "mock_action": "increase_volume",
    },
    "music_dislikeness": {
        "domain": "media",
        "route": "MediaSkill",
        "mock_action": "dislike_current_track",
    },
    "music_likeness": {
        "domain": "media",
        "route": "MediaSkill",
        "mock_action": "like_current_track",
    },
    "music_query": {
        "domain": "media",
        "route": "MediaSkill",
        "mock_action": "query_music_info",
    },
    "music_settings": {
        "domain": "media",
        "route": "MediaSkill",
        "mock_action": "update_music_setting",
    },
    "play_audiobook": {
        "domain": "media",
        "route": "MediaSkill",
        "mock_action": "play_audiobook",
    },
    "play_game": {
        "domain": "media",
        "route": "MediaSkill",
        "mock_action": "launch_game",
    },
    "play_music": {
        "domain": "media",
        "route": "MediaSkill",
        "mock_action": "play_music_playlist",
    },
    "play_podcasts": {
        "domain": "media",
        "route": "MediaSkill",
        "mock_action": "play_podcast",
    },
    "play_radio": {
        "domain": "media",
        "route": "MediaSkill",
        "mock_action": "play_radio_station",
    },
    "qa_currency": {
        "domain": "qa",
        "route": "KnowledgeSkill",
        "mock_action": "answer_currency_question",
    },
    "qa_definition": {
        "domain": "qa",
        "route": "KnowledgeSkill",
        "mock_action": "answer_definition_question",
    },
    "qa_factoid": {
        "domain": "qa",
        "route": "KnowledgeSkill",
        "mock_action": "answer_factoid_question",
    },
    "qa_maths": {
        "domain": "qa",
        "route": "KnowledgeSkill",
        "mock_action": "answer_math_question",
    },
    "qa_stock": {
        "domain": "qa",
        "route": "KnowledgeSkill",
        "mock_action": "answer_stock_question",
    },
    "takeaway_order": {
        "domain": "takeaway",
        "route": "TakeawaySkill",
        "mock_action": "create_takeaway_order",
    },
    "takeaway_query": {
        "domain": "takeaway",
        "route": "TakeawaySkill",
        "mock_action": "query_takeaway_order",
    },
    "transport_query": {
        "domain": "transport",
        "route": "TransportSkill",
        "mock_action": "query_transport_schedule",
    },
    "transport_taxi": {
        "domain": "transport",
        "route": "TransportSkill",
        "mock_action": "book_taxi",
    },
    "transport_ticket": {
        "domain": "transport",
        "route": "TransportSkill",
        "mock_action": "book_transport_ticket",
    },
    "transport_traffic": {
        "domain": "transport",
        "route": "TransportSkill",
        "mock_action": "query_traffic_status",
    },
    "weather_query": {
        "domain": "weather",
        "route": "WeatherSkill",
        "mock_action": "query_weather_forecast",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="中文语音助手技能路由 Demo")
    parser.add_argument("--text", required=True, help="用户输入的一句话。")
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000/v1",
        help="vLLM OpenAI-compatible base url.",
    )
    parser.add_argument("--model", default="intent-qwen3-4b", help="vLLM served model name.")
    parser.add_argument("--timeout", type=int, default=60, help="HTTP timeout in seconds.")
    return parser.parse_args()


def build_payload(text: str, model: str) -> dict:
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"请识别这句话的意图类别：\n{text}"},
        ],
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": 64,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def request_intent(base_url: str, payload: dict, timeout: int) -> str:
    response = requests.post(
        f"{base_url}/chat/completions",
        headers={"Content-Type": "application/json"},
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        timeout=timeout,
    )
    response.raise_for_status()
    result = response.json()
    return result["choices"][0]["message"]["content"]


def parse_intent(content: str) -> str | None:
    try:
        obj = json.loads(content.strip())
    except json.JSONDecodeError:
        return None

    if not isinstance(obj, dict):
        return None

    intent = obj.get("intent")
    if not isinstance(intent, str):
        return None

    intent = intent.strip()
    if not intent:
        return None

    return intent


def route_intent(utterance: str, intent: str | None) -> dict:
    if intent is None:
        return {"utterance": utterance, **FALLBACK_RESULT}

    route_info = ROUTE_TABLE.get(intent)
    if route_info is None:
        return {"utterance": utterance, **FALLBACK_RESULT}

    return {
        "utterance": utterance,
        "intent": intent,
        "domain": route_info["domain"],
        "route": route_info["route"],
        "mock_action": route_info["mock_action"],
    }


def main() -> None:
    args = parse_args()
    payload = build_payload(args.text, args.model)

    try:
        content = request_intent(args.base_url, payload, args.timeout)
    except requests.RequestException as exc:
        raise SystemExit(f"vLLM request failed: {exc}") from exc

    result = route_intent(args.text, parse_intent(content))
    json.dump(result, sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
