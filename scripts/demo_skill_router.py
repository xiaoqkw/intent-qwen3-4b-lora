import argparse
import json
import sys

import requests

from skill_router_mapping import FALLBACK_RESULT, ROUTE_TABLE


SYSTEM_PROMPT = (
    "你是中文语音助手的意图识别模型。"
    "请根据用户输入判断唯一最合适的意图类别。"
    "只输出 JSON，格式为 {\"intent\": \"...\"}，不要输出额外解释。"
)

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
