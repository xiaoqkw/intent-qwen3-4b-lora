from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import requests
import torch

from ambiguity_rules import build_rule_signals, decide_bert_or_clarify, finalize_with_qwen
from bert_baseline_common import load_label_space, load_model_and_tokenizer, resolve_local_bert_model_dir
from intent_taxonomy import CLARIFICATION_INTENT
from skill_router_mapping import FALLBACK_RESULT, ROUTE_TABLE


SYSTEM_PROMPT = (
    "你是中文语音助手的意图识别模型。"
    "请根据用户输入判断唯一最合适的意图类别。"
    "只输出 JSON，格式为 {\"intent\": \"...\"}，不要输出额外解释。"
)


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Cascade demo router: BERT -> Qwen -> clarification.")
    parser.add_argument("--text", required=True)
    parser.add_argument("--bert-model-name-or-path", default=str(project_root / "outputs" / "bert_baseline_best"))
    parser.add_argument("--label-space-file", type=Path, default=project_root / "data" / "processed" / "label_space.json")
    parser.add_argument("--qwen-base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--qwen-model", default="intent-qwen3-4b")
    parser.add_argument("--temperature-file", type=Path, required=True)
    parser.add_argument("--t-base", type=float, required=True)
    parser.add_argument("--t-high", type=float, required=True)
    parser.add_argument("--m-high", type=float, required=True)
    parser.add_argument("--m-clarify", type=float, required=True)
    parser.add_argument("--m-pattern", type=float, required=True)
    parser.add_argument("--m-highrisk-pair", type=float, required=True)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    return parser.parse_args()


def resolve_device(device_arg: str) -> str:
    if device_arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device_arg


def load_temperature(path: Path) -> float:
    with path.open("r", encoding="utf-8") as f:
        return float(json.load(f)["temperature"])


def bert_predict(text: str, model, tokenizer, label_space: list[str], temperature: float, device: str) -> dict:
    encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
    if device == "cuda":
        encoded = {key: value.to(model.device) for key, value in encoded.items()}
    with torch.no_grad():
        logits = model(**encoded).logits.detach().cpu().numpy()
    raw_probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()[0]
    calibrated_probs = torch.softmax(torch.tensor(logits / temperature), dim=-1).numpy()[0]
    raw_order = np.argsort(raw_probs)[::-1]
    calibrated_order = np.argsort(calibrated_probs)[::-1]
    raw_pred = int(raw_order[0])
    calibrated_pred = int(calibrated_order[0])
    calibrated_top2 = int(calibrated_order[1])
    return {
        "intent_raw": label_space[raw_pred],
        "intent_calibrated": label_space[calibrated_pred],
        "confidence_raw": float(raw_probs.max()),
        "confidence_calibrated": float(calibrated_probs.max()),
        "top2_intent_calibrated": label_space[calibrated_top2],
        "top2_confidence_calibrated": float(calibrated_probs[calibrated_top2]),
        "top2_margin_calibrated": float(calibrated_probs.max() - calibrated_probs[calibrated_top2]),
    }


def request_qwen(text: str, base_url: str, model: str, timeout: int) -> str | None:
    payload = {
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
    response = requests.post(
        f"{base_url}/chat/completions",
        headers={"Content-Type": "application/json"},
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        timeout=timeout,
    )
    response.raise_for_status()
    result = response.json()
    content = result["choices"][0]["message"]["content"]
    try:
        parsed = json.loads(content.strip())
    except json.JSONDecodeError:
        return None
    intent = parsed.get("intent")
    return intent.strip() if isinstance(intent, str) and intent.strip() else None


def build_route_result(
    utterance: str,
    intent: str,
    decision_source: str,
    confidence_raw: float,
    confidence_calibrated: float,
    clarification_triggered: bool,
    bert_top1_label: str,
    bert_top2_label: str,
    bert_top2_margin: float,
    top1_groups: list[str],
    top2_groups: list[str],
    matched_pattern_groups: list[str],
    decision_reason: str,
) -> dict:
    route_info = ROUTE_TABLE.get(intent)
    if route_info is None:
        return {
            "utterance": utterance,
            **FALLBACK_RESULT,
            "decision_source": decision_source,
            "bert_confidence_raw": confidence_raw,
            "bert_confidence_calibrated": confidence_calibrated,
            "bert_top1_label": bert_top1_label,
            "bert_top2_label": bert_top2_label,
            "bert_top2_margin": bert_top2_margin,
            "top1_groups": top1_groups,
            "top2_groups": top2_groups,
            "matched_pattern_groups": matched_pattern_groups,
            "clarification_triggered": clarification_triggered,
            "decision_reason": decision_reason,
        }
    return {
        "utterance": utterance,
        "intent": intent,
        "domain": route_info["domain"],
        "route": route_info["route"],
        "mock_action": route_info["mock_action"],
        "decision_source": decision_source,
        "bert_confidence_raw": confidence_raw,
        "bert_confidence_calibrated": confidence_calibrated,
        "bert_top1_label": bert_top1_label,
        "bert_top2_label": bert_top2_label,
        "bert_top2_margin": bert_top2_margin,
        "top1_groups": top1_groups,
        "top2_groups": top2_groups,
        "matched_pattern_groups": matched_pattern_groups,
        "clarification_triggered": clarification_triggered,
        "decision_reason": decision_reason,
    }


def main() -> None:
    args = parse_args()
    label_space = load_label_space(args.label_space_file)
    temperature = load_temperature(args.temperature_file)
    device = resolve_device(args.device)
    args.bert_model_name_or_path = resolve_local_bert_model_dir(args.bert_model_name_or_path)
    model, tokenizer = load_model_and_tokenizer(args.bert_model_name_or_path)
    if device == "cuda":
        model = model.to("cuda")
    model.eval()

    bert_result = bert_predict(args.text, model, tokenizer, label_space, temperature, device)
    signals = build_rule_signals(
        args.text,
        bert_result["intent_calibrated"],
        bert_result["top2_intent_calibrated"],
        bert_result["confidence_calibrated"],
        bert_result["top2_confidence_calibrated"],
    )
    initial_policy, decision_reason = decide_bert_or_clarify(
        signals,
        t_base=args.t_base,
        t_high=args.t_high,
        m_high=args.m_high,
        m_clarify=args.m_clarify,
        m_pattern=args.m_pattern,
        m_highrisk_pair=args.m_highrisk_pair,
    )

    if initial_policy == "bert_direct":
        result = build_route_result(
            args.text,
            bert_result["intent_calibrated"],
            "bert",
            bert_result["confidence_raw"],
            bert_result["confidence_calibrated"],
            False,
            bert_result["intent_calibrated"],
            bert_result["top2_intent_calibrated"],
            bert_result["top2_margin_calibrated"],
            sorted(signals["top1_groups"]),
            sorted(signals["top2_groups"]),
            sorted(signals["matched_rule_groups"]),
            decision_reason,
        )
    elif initial_policy == "need_clarification":
        result = build_route_result(
            args.text,
            CLARIFICATION_INTENT,
            "clarification",
            bert_result["confidence_raw"],
            bert_result["confidence_calibrated"],
            True,
            bert_result["intent_calibrated"],
            bert_result["top2_intent_calibrated"],
            bert_result["top2_margin_calibrated"],
            sorted(signals["top1_groups"]),
            sorted(signals["top2_groups"]),
            sorted(signals["matched_rule_groups"]),
            decision_reason,
        )
    else:
        try:
            qwen_intent = request_qwen(args.text, args.qwen_base_url, args.qwen_model, args.timeout)
        except requests.RequestException as exc:
            raise SystemExit(f"Qwen request failed: {exc}") from exc

        final_intent, final_reason = finalize_with_qwen(bert_result["intent_calibrated"], qwen_intent)
        result = build_route_result(
            args.text,
            final_intent,
            "clarification" if final_intent == CLARIFICATION_INTENT else "qwen",
            bert_result["confidence_raw"],
            bert_result["confidence_calibrated"],
            final_intent == CLARIFICATION_INTENT,
            bert_result["intent_calibrated"],
            bert_result["top2_intent_calibrated"],
            bert_result["top2_margin_calibrated"],
            sorted(signals["top1_groups"]),
            sorted(signals["top2_groups"]),
            sorted(signals["matched_rule_groups"]),
            final_reason,
        )

    json.dump(result, sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
