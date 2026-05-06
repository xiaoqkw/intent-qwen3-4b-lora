import argparse
import json

import requests


SYSTEM_PROMPT = (
    "你是中文语音助手的意图识别模型。"
    "请根据用户输入判断唯一最合适的意图类别。"
    "只输出 JSON，格式为 {\"intent\": \"...\"}，不要输出额外解释。"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test vLLM OpenAI-compatible intent API.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1", help="OpenAI-compatible base url.")
    parser.add_argument("--model", default="intent-qwen3-4b", help="Served model name.")
    parser.add_argument("--text", required=True, help="Input utterance.")
    parser.add_argument("--timeout", type=int, default=60, help="HTTP timeout in seconds.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = {
        "model": args.model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"请识别这句话的意图类别：\n{args.text}"},
        ],
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": 64,
        "chat_template_kwargs": {"enable_thinking": False},
    }

    response = requests.post(
        f"{args.base_url}/chat/completions",
        headers={"Content-Type": "application/json"},
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        timeout=args.timeout,
    )
    response.raise_for_status()
    result = response.json()
    content = result["choices"][0]["message"]["content"]
    print(content)


if __name__ == "__main__":
    main()
