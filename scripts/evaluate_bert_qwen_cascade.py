from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from ambiguity_rules import build_rule_signals, decide_bert_or_clarify, finalize_with_qwen
from bert_baseline_common import load_label_space
from intent_taxonomy import CLARIFICATION_INTENT, HIGH_RISK_INTENTS, INTENT_TO_DOMAIN


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Evaluate clarification-priority BERT→Qwen cascade policy.")
    parser.add_argument("--bert-test-metadata", type=Path, required=True)
    parser.add_argument("--bert-test-logits", type=Path, required=True)
    parser.add_argument("--qwen-test-predictions", type=Path, default=project_root / "eval" / "intent_eval_merged" / "predictions.jsonl")
    parser.add_argument("--qwen-validation-predictions", type=Path, default=project_root / "eval" / "intent_eval_validation" / "predictions.jsonl")
    parser.add_argument("--bert-validation-metadata", type=Path, required=True)
    parser.add_argument("--bert-validation-logits", type=Path, required=True)
    parser.add_argument("--validation-ambiguity-set-file", type=Path, default=project_root / "analysis" / "ambiguity_set_validation.jsonl")
    parser.add_argument("--test-ambiguity-set-file", type=Path, default=project_root / "analysis" / "ambiguity_set_test.jsonl")
    parser.add_argument("--temperature-file", type=Path, required=True)
    parser.add_argument("--label-space-file", type=Path, default=project_root / "data" / "processed" / "label_space.json")
    parser.add_argument("--output-dir", type=Path, default=project_root / "eval" / "cascade" / "bert_qwen_clarification_priority_test")
    parser.add_argument(
        "--baseline-threshold-file",
        type=Path,
        default=project_root / "eval" / "cascade" / "bert_qwen_calibrated" / "recommended_threshold.json",
    )
    parser.add_argument("--t-base-grid", default="0.45,0.50,0.55")
    parser.add_argument("--t-high-grid", default="0.75,0.80,0.85,0.90")
    parser.add_argument("--m-high-grid", default="0.15,0.20,0.25,0.30")
    parser.add_argument("--m-clarify-grid", default="0.10,0.15,0.20,0.25")
    parser.add_argument("--m-pattern-grid", default="0.15,0.20,0.25")
    parser.add_argument("--m-highrisk-pair-grid", default="0.10,0.15,0.20,0.25")
    parser.add_argument("--bert-latency-ms", type=float, default=5.0)
    parser.add_argument("--qwen-latency-ms", type=float, default=434.0)
    parser.add_argument("--max-clarification-rate", type=float, default=0.08)
    parser.add_argument("--min-bert-direct-rate", type=float, default=0.75)
    parser.add_argument("--max-macro-f1-drop", type=float, default=0.005)
    return parser.parse_args()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def load_temperature(path: Path) -> float:
    with path.open("r", encoding="utf-8") as f:
        return float(json.load(f)["temperature"])


def validate_logits_matrix(logits: np.ndarray, metadata: list[dict[str, Any]], label_space: list[str], source_name: str) -> None:
    if logits.ndim != 2:
        raise ValueError(f"{source_name} logits must be 2D, got shape {tuple(logits.shape)}")
    if logits.shape[0] != len(metadata):
        raise ValueError(
            f"{source_name} logits row count {logits.shape[0]} does not match metadata rows {len(metadata)}"
        )
    if logits.shape[1] != len(label_space):
        raise ValueError(
            f"{source_name} logits label dimension {logits.shape[1]} does not match label space size {len(label_space)}"
        )


def parse_threshold_grid(raw: str) -> list[float]:
    return [float(item.strip()) for item in raw.split(",") if item.strip()]


def top_label_confidence(logits: np.ndarray, temperature: float) -> tuple[np.ndarray, np.ndarray]:
    scaled = logits / temperature
    shifted = scaled - scaled.max(axis=1, keepdims=True)
    probs = np.exp(shifted)
    probs /= probs.sum(axis=1, keepdims=True)
    pred_ids = probs.argmax(axis=1)
    confidence = probs.max(axis=1)
    return pred_ids, confidence


def top2_from_logits(logits: np.ndarray, temperature: float) -> tuple[np.ndarray, np.ndarray]:
    scaled = logits / temperature
    shifted = scaled - scaled.max(axis=1, keepdims=True)
    probs = np.exp(shifted)
    probs /= probs.sum(axis=1, keepdims=True)
    sorted_ids = np.argsort(probs, axis=1)[:, ::-1]
    top2_ids = sorted_ids[:, 1]
    top2_conf = probs[np.arange(len(probs)), top2_ids]
    return top2_ids, top2_conf


def validate_alignment(reference: list[dict[str, Any]], other: list[dict[str, Any]], name: str) -> None:
    if len(reference) != len(other):
        raise ValueError(f"row count mismatch between BERT and {name}: {len(reference)} vs {len(other)}")
    for left, right in zip(reference, other):
        if int(left["index"]) != int(right["index"]):
            raise ValueError(f"index mismatch between BERT and {name}: {left['index']} vs {right['index']}")


def build_qwen_index(rows: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    return {int(row["index"]): row for row in rows}


def compute_non_clarified_metrics(gold: list[str], pred: list[str], clarification_mask: list[bool], label_space: list[str]) -> tuple[float | None, float | None]:
    from sklearn.metrics import accuracy_score, f1_score

    filtered = [(g, p) for g, p, clarify in zip(gold, pred, clarification_mask) if not clarify]
    if not filtered:
        return None, None
    filtered_gold = [item[0] for item in filtered]
    filtered_pred = [item[1] for item in filtered]
    return (
        float(accuracy_score(filtered_gold, filtered_pred)),
        float(f1_score(filtered_gold, filtered_pred, labels=label_space, average="macro", zero_division=0)),
    )


def evaluate_policy(
    bert_metadata: list[dict[str, Any]],
    bert_top1_ids: np.ndarray,
    bert_top1_confidence: np.ndarray,
    bert_top2_ids: np.ndarray,
    bert_top2_confidence: np.ndarray,
    qwen_index: dict[int, dict[str, Any]],
    label_space: list[str],
    policy_config: dict[str, float],
    bert_latency_ms: float,
    qwen_latency_ms: float,
) -> dict[str, Any]:
    from sklearn.metrics import accuracy_score, f1_score

    gold, pred = [], []
    clarification_mask = []
    sample_decision_reasons = []
    sample_signals = []
    bert_direct = 0
    qwen_fallback = 0
    clarification = 0
    latency_samples = []

    for row, top1_id, top1_conf, top2_id, top2_conf in zip(
        bert_metadata,
        bert_top1_ids,
        bert_top1_confidence,
        bert_top2_ids,
        bert_top2_confidence,
    ):
        gold_intent = row["gold_intent"]
        bert_intent = label_space[int(top1_id)]
        bert_top2_intent = label_space[int(top2_id)]
        qwen_row = qwen_index[int(row["index"])]
        qwen_intent = qwen_row["predicted_intent"]
        signals = build_rule_signals(row["user"], bert_intent, bert_top2_intent, float(top1_conf), float(top2_conf))
        initial_policy, decision_reason = decide_bert_or_clarify(
            signals,
            t_base=policy_config["t_base"],
            t_high=policy_config["t_high"],
            m_high=policy_config["m_high"],
            m_clarify=policy_config["m_clarify"],
            m_pattern=policy_config["m_pattern"],
            m_highrisk_pair=policy_config["m_highrisk_pair"],
        )

        if initial_policy == "bert_direct":
            final_intent = bert_intent
            clarification_now = False
            bert_direct += 1
            latency_samples.append(bert_latency_ms)
        elif initial_policy == "need_clarification":
            final_intent = CLARIFICATION_INTENT
            clarification_now = True
            clarification += 1
            latency_samples.append(qwen_latency_ms)
        else:
            final_intent, qwen_reason = finalize_with_qwen(bert_intent, qwen_intent)
            clarification_now = final_intent == CLARIFICATION_INTENT
            if clarification_now:
                clarification += 1
                decision_reason = qwen_reason
            else:
                qwen_fallback += 1
                decision_reason = qwen_reason
            latency_samples.append(qwen_latency_ms)

        gold.append(gold_intent)
        pred.append(final_intent)
        clarification_mask.append(clarification_now)
        sample_decision_reasons.append(decision_reason)
        sample_signals.append(signals)

    num_samples = len(gold)
    all_sample_accuracy = float(accuracy_score(gold, pred))
    all_sample_macro_f1 = float(f1_score(gold, pred, labels=label_space, average="macro", zero_division=0))
    non_clarified_accuracy, non_clarified_macro_f1 = compute_non_clarified_metrics(gold, pred, clarification_mask, label_space)

    return {
        **policy_config,
        "bert_direct_rate": bert_direct / num_samples,
        "qwen_fallback_rate": qwen_fallback / num_samples,
        "clarification_rate": clarification / num_samples,
        "all_sample_accuracy_with_clarification_as_failure": all_sample_accuracy,
        "all_sample_macro_f1_with_clarification_as_failure": all_sample_macro_f1,
        "non_clarified_accuracy": non_clarified_accuracy,
        "non_clarified_macro_f1": non_clarified_macro_f1,
        "avg_latency_ms": float(np.mean(latency_samples)),
        "modeled_p99_latency_ms": float(np.percentile(latency_samples, 99)),
        "gold": gold,
        "pred": pred,
        "clarification_mask": clarification_mask,
        "sample_rows": [
            {
                "index": int(row["index"]),
                "user": row["user"],
                "gold_intent": row["gold_intent"],
                "bert_predicted_intent": label_space[int(top1_id)],
                "bert_top2_intent": label_space[int(top2_id)],
                "bert_confidence_calibrated": float(top1_conf),
                "bert_top2_confidence_calibrated": float(top2_conf),
                "bert_top2_margin_calibrated": float(top1_conf - top2_conf),
                "top1_groups": sorted(signals["top1_groups"]),
                "top2_groups": sorted(signals["top2_groups"]),
                "matched_pattern_groups": sorted(signals["matched_rule_groups"]),
                "qwen_predicted_intent": qwen_index[int(row["index"])]["predicted_intent"],
                "final_intent": final_intent,
                "clarification_triggered": clarification_now,
                "decision_reason": decision_reason,
            }
            for row, top1_id, top1_conf, top2_id, top2_conf, final_intent, clarification_now, decision_reason, signals in zip(
                bert_metadata,
                bert_top1_ids,
                bert_top1_confidence,
                bert_top2_ids,
                bert_top2_confidence,
                pred,
                clarification_mask,
                sample_decision_reasons,
                sample_signals,
            )
        ],
    }


def select_policy(
    validation_results: list[dict[str, Any]],
    baseline_macro_f1: float,
    max_macro_f1_drop: float,
    max_clarification_rate: float,
    min_bert_direct_rate: float,
) -> dict[str, Any]:
    eligible = [
        row
        for row in validation_results
        if row["all_sample_macro_f1_with_clarification_as_failure"] >= baseline_macro_f1 - max_macro_f1_drop
        and row["clarification_rate"] <= max_clarification_rate
        and row["bert_direct_rate"] >= min_bert_direct_rate
    ]
    if not eligible:
        raise ValueError("no rule configuration satisfies validation constraints")
    eligible.sort(
        key=lambda row: (
            -row["validation_policy_success_rate"],
            -row["all_sample_macro_f1_with_clarification_as_failure"],
            row["clarification_rate"],
            row["avg_latency_ms"],
        )
    )
    return eligible[0]


def save_tradeoff_plot(df: pd.DataFrame, output_path: Path) -> None:
    fig, ax1 = plt.subplots(figsize=(8, 6))
    ax1.plot(df["bert_direct_rate"], df["all_sample_macro_f1_with_clarification_as_failure"], marker="o", color="#4C78A8")
    for _, row in df.iterrows():
        label = (
            f"tb={row['t_base']:.2f}\n"
            f"th={row['t_high']:.2f}\n"
            f"mh={row['m_high']:.2f}\n"
            f"mc={row['m_clarify']:.2f}\n"
            f"mp={row['m_pattern']:.2f}\n"
            f"mr={row['m_highrisk_pair']:.2f}"
        )
        ax1.annotate(
            label,
            (row["bert_direct_rate"], row["all_sample_macro_f1_with_clarification_as_failure"]),
            fontsize=8,
        )
    ax1.set_xlabel("BERT Direct Rate")
    ax1.set_ylabel("All-sample Macro-F1 (clarification as failure)")
    ax2 = ax1.twinx()
    ax2.plot(df["bert_direct_rate"], df["avg_latency_ms"], marker="s", color="#E45756")
    ax2.set_ylabel("Avg Latency (ms)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def evaluate_ambiguity_set(ambiguity_rows: list[dict[str, Any]], sample_rows: list[dict[str, Any]], split_name: str) -> pd.DataFrame:
    import pandas as pd

    lookup = build_sample_row_lookup(sample_rows)
    output_rows = []
    correct = 0
    validated_rows = validate_ambiguity_rows(ambiguity_rows, lookup, split_name)
    for row, sample in validated_rows:
        if sample["clarification_triggered"]:
            actual_policy = "need_clarification"
        elif sample["final_intent"] == sample["bert_predicted_intent"]:
            actual_policy = "bert_direct"
        else:
            actual_policy = "qwen_fallback"
        is_match = actual_policy == row["expected_policy"]
        correct += int(is_match)
        output_rows.append(
            {
                "split": row["split"],
                "sample_index": int(row["sample_index"]),
                "text": row["text"],
                "gold_intent": row["gold_intent"],
                "ambiguity_group_candidates": "|".join(row["ambiguity_group_candidates"]),
                "ambiguity_type": row["ambiguity_type"],
                "expected_policy": row["expected_policy"],
                "actual_policy": actual_policy,
                "is_match": is_match,
            }
        )
    df = pd.DataFrame(output_rows)
    df.attrs["policy_success_rate"] = (correct / len(output_rows)) if output_rows else 0.0
    return df


def build_sample_row_lookup(sample_rows: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    return {int(row["index"]): row for row in sample_rows}


def validate_ambiguity_rows(
    ambiguity_rows: list[dict[str, Any]],
    sample_lookup: dict[int, dict[str, Any]],
    split_name: str,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    validated = []
    required_fields = {"split", "sample_index", "text", "gold_intent", "ambiguity_group_candidates", "ambiguity_type", "expected_policy"}
    for row in ambiguity_rows:
        missing_fields = sorted(required_fields - set(row))
        if missing_fields:
            raise ValueError(f"ambiguity_set row is missing required fields: {missing_fields}")
        if row["split"] != split_name:
            raise ValueError(f"ambiguity_set split mismatch: expected {split_name}, got {row['split']}")

        sample = sample_lookup.get(int(row["sample_index"]))
        if sample is None:
            raise ValueError(f"ambiguity_set sample_index not found in cascade sample rows: {row['sample_index']}")
        if sample["user"] != row["text"]:
            raise ValueError(
                f"ambiguity_set text mismatch at sample_index {row['sample_index']}: "
                f"{row['text']!r} != {sample['user']!r}"
            )
        if sample["gold_intent"] != row["gold_intent"]:
            raise ValueError(
                f"ambiguity_set gold_intent mismatch at sample_index {row['sample_index']}: "
                f"{row['gold_intent']!r} != {sample['gold_intent']!r}"
            )
        validated.append((row, sample))
    return validated


def compute_ambiguity_success_rate(
    ambiguity_rows: list[dict[str, Any]],
    sample_lookup: dict[int, dict[str, Any]],
    split_name: str,
) -> float:
    validated_rows = validate_ambiguity_rows(ambiguity_rows, sample_lookup, split_name)
    if not validated_rows:
        return 0.0

    correct = 0
    for row, sample in validated_rows:
        if sample["clarification_triggered"]:
            actual_policy = "need_clarification"
        elif sample["final_intent"] == sample["bert_predicted_intent"]:
            actual_policy = "bert_direct"
        else:
            actual_policy = "qwen_fallback"
        correct += int(actual_policy == row["expected_policy"])
    return correct / len(validated_rows)


def save_per_domain_coverage(sample_rows: list[dict[str, Any]], label_space: list[str], output_path: Path) -> None:
    import pandas as pd
    from sklearn.metrics import accuracy_score, f1_score

    rows = []
    for domain in sorted(set(INTENT_TO_DOMAIN[intent] for intent in label_space)):
        domain_rows = [row for row in sample_rows if INTENT_TO_DOMAIN.get(row["gold_intent"], "unknown") == domain]
        if not domain_rows:
            continue
        gold = [row["gold_intent"] for row in domain_rows]
        pred = [row["final_intent"] for row in domain_rows]
        clarification_mask = [bool(row["clarification_triggered"]) for row in domain_rows]
        bert_direct_rate = sum(row["final_intent"] == row["bert_predicted_intent"] and not row["clarification_triggered"] for row in domain_rows) / len(domain_rows)
        qwen_fallback_rate = sum(
            row["final_intent"] == row["qwen_predicted_intent"] and not row["clarification_triggered"] and row["final_intent"] != row["bert_predicted_intent"]
            for row in domain_rows
        ) / len(domain_rows)
        clarification_rate = sum(clarification_mask) / len(domain_rows)
        non_clarified_accuracy, _ = compute_non_clarified_metrics(gold, pred, clarification_mask, label_space)
        rows.append(
            {
                "domain": domain,
                "domain_definition": "project-level grouped domains",
                "num_samples": len(domain_rows),
                "bert_direct_rate": bert_direct_rate,
                "qwen_fallback_rate": qwen_fallback_rate,
                "clarification_rate": clarification_rate,
                "all_sample_accuracy_with_clarification_as_failure": float(accuracy_score(gold, pred)),
                "all_sample_macro_f1_with_clarification_as_failure": float(
                    f1_score(gold, pred, labels=label_space, average="macro", zero_division=0)
                ),
                "non_clarified_accuracy": non_clarified_accuracy,
            }
        )
    pd.DataFrame(rows).to_csv(output_path, index=False, encoding="utf-8-sig")


def save_ambiguity_rule_breakdown(sample_rows: list[dict[str, Any]], output_path: Path) -> None:
    import pandas as pd

    rows = []
    for row in sample_rows:
        rows.append(
            {
                "index": row["index"],
                "user": row["user"],
                "gold_intent": row["gold_intent"],
                "bert_predicted_intent": row["bert_predicted_intent"],
                "bert_top2_intent": row["bert_top2_intent"],
                "bert_confidence_calibrated": row["bert_confidence_calibrated"],
                "bert_top2_confidence_calibrated": row["bert_top2_confidence_calibrated"],
                "bert_top2_margin_calibrated": row["bert_top2_margin_calibrated"],
                "top1_groups": "|".join(row["top1_groups"]),
                "top2_groups": "|".join(row["top2_groups"]),
                "matched_pattern_groups": "|".join(row["matched_pattern_groups"]),
                "qwen_predicted_intent": row["qwen_predicted_intent"],
                "final_intent": row["final_intent"],
                "clarification_triggered": row["clarification_triggered"],
                "decision_reason": row["decision_reason"],
            }
        )
    pd.DataFrame(rows).to_csv(output_path, index=False, encoding="utf-8-sig")


def load_baseline_validation_result(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    validation_row = payload.get("validation_row")
    if not isinstance(validation_row, dict):
        raise ValueError(f"baseline threshold file {path} is missing validation_row")
    baseline_macro_f1 = validation_row.get("all_sample_macro_f1_with_clarification_as_failure")
    if not isinstance(baseline_macro_f1, (int, float)):
        raise ValueError(
            f"baseline threshold file {path} is missing all_sample_macro_f1_with_clarification_as_failure in validation_row"
        )

    return {
        "source_path": str(path),
        "all_sample_macro_f1_with_clarification_as_failure": float(baseline_macro_f1),
        "validation_row": validation_row,
    }


def main() -> None:
    import pandas as pd

    args = parse_args()
    ensure_dir(args.output_dir)

    label_space = load_label_space(args.label_space_file)
    temperature = load_temperature(args.temperature_file)
    t_base_grid = parse_threshold_grid(args.t_base_grid)
    t_high_grid = parse_threshold_grid(args.t_high_grid)
    m_high_grid = parse_threshold_grid(args.m_high_grid)
    m_clarify_grid = parse_threshold_grid(args.m_clarify_grid)
    m_pattern_grid = parse_threshold_grid(args.m_pattern_grid)
    m_highrisk_pair_grid = parse_threshold_grid(args.m_highrisk_pair_grid)
    validation_ambiguity_rows = load_jsonl(args.validation_ambiguity_set_file)
    test_ambiguity_rows = load_jsonl(args.test_ambiguity_set_file)

    bert_validation_metadata = load_jsonl(args.bert_validation_metadata)
    bert_test_metadata = load_jsonl(args.bert_test_metadata)
    bert_validation_logits = np.load(args.bert_validation_logits)
    bert_test_logits = np.load(args.bert_test_logits)
    qwen_validation_rows = load_jsonl(args.qwen_validation_predictions)
    qwen_test_rows = load_jsonl(args.qwen_test_predictions)

    validate_logits_matrix(bert_validation_logits, bert_validation_metadata, label_space, "bert validation")
    validate_logits_matrix(bert_test_logits, bert_test_metadata, label_space, "bert test")

    validate_alignment(bert_validation_metadata, qwen_validation_rows, "Qwen validation predictions")
    validate_alignment(bert_test_metadata, qwen_test_rows, "Qwen test predictions")

    bert_validation_pred_ids, bert_validation_conf = top_label_confidence(bert_validation_logits, temperature)
    bert_test_pred_ids, bert_test_conf = top_label_confidence(bert_test_logits, temperature)
    bert_validation_top2_ids, bert_validation_top2_conf = top2_from_logits(bert_validation_logits, temperature)
    bert_test_top2_ids, bert_test_top2_conf = top2_from_logits(bert_test_logits, temperature)
    qwen_validation_macro_f1 = float(
        __import__("sklearn.metrics", fromlist=["f1_score"]).f1_score(
            [row["gold_intent"] for row in qwen_validation_rows],
            [row["predicted_intent"] for row in qwen_validation_rows],
            labels=label_space,
            average="macro",
            zero_division=0,
        )
    )

    qwen_validation_index = build_qwen_index(qwen_validation_rows)
    qwen_test_index = build_qwen_index(qwen_test_rows)

    baseline_validation_result = load_baseline_validation_result(args.baseline_threshold_file)

    validation_results = []
    for t_base, t_high, m_high, m_clarify, m_pattern, m_highrisk_pair in itertools.product(
        t_base_grid,
        t_high_grid,
        m_high_grid,
        m_clarify_grid,
        m_pattern_grid,
        m_highrisk_pair_grid,
    ):
        policy_config = {
            "t_base": t_base,
            "t_high": t_high,
            "m_high": m_high,
            "m_clarify": m_clarify,
            "m_pattern": m_pattern,
            "m_highrisk_pair": m_highrisk_pair,
        }
        row = evaluate_policy(
            bert_validation_metadata,
            bert_validation_pred_ids,
            bert_validation_conf,
            bert_validation_top2_ids,
            bert_validation_top2_conf,
            qwen_validation_index,
            label_space,
            policy_config,
            args.bert_latency_ms,
            args.qwen_latency_ms,
        )
        sample_lookup = build_sample_row_lookup(row["sample_rows"])
        row["validation_policy_success_rate"] = compute_ambiguity_success_rate(
            validation_ambiguity_rows,
            sample_lookup,
            "validation",
        )
        validation_results.append(row)

    recommended = select_policy(
        validation_results,
        baseline_macro_f1=baseline_validation_result["all_sample_macro_f1_with_clarification_as_failure"],
        max_macro_f1_drop=args.max_macro_f1_drop,
        max_clarification_rate=args.max_clarification_rate,
        min_bert_direct_rate=args.min_bert_direct_rate,
    )

    test_result = evaluate_policy(
        bert_test_metadata,
        bert_test_pred_ids,
        bert_test_conf,
        bert_test_top2_ids,
        bert_test_top2_conf,
        qwen_test_index,
        label_space,
        {
            "t_base": recommended["t_base"],
            "t_high": recommended["t_high"],
            "m_high": recommended["m_high"],
            "m_clarify": recommended["m_clarify"],
            "m_pattern": recommended["m_pattern"],
            "m_highrisk_pair": recommended["m_highrisk_pair"],
        },
        args.bert_latency_ms,
        args.qwen_latency_ms,
    )

    risk_rows = [
        {key: value for key, value in row.items() if key not in {"gold", "pred", "clarification_mask", "sample_rows"}}
        for row in validation_results
    ]
    risk_df = pd.DataFrame(risk_rows)
    risk_df.to_csv(args.output_dir / "risk_coverage.csv", index=False, encoding="utf-8-sig")
    save_tradeoff_plot(risk_df, args.output_dir / "cost_latency_quality.png")

    validation_ambiguity_df = evaluate_ambiguity_set(validation_ambiguity_rows, recommended["sample_rows"], "validation")
    validation_ambiguity_df.to_csv(args.output_dir / "validation_ambiguity_eval.csv", index=False, encoding="utf-8-sig")
    test_ambiguity_df = evaluate_ambiguity_set(test_ambiguity_rows, test_result["sample_rows"], "test")
    test_ambiguity_df.to_csv(args.output_dir / "test_ambiguity_eval.csv", index=False, encoding="utf-8-sig")
    save_per_domain_coverage(test_result["sample_rows"], label_space, args.output_dir / "per_domain_coverage.csv")
    save_ambiguity_rule_breakdown(test_result["sample_rows"], args.output_dir / "ambiguity_rule_breakdown.csv")

    recommended_payload = {
        "t_base": recommended["t_base"],
        "t_high": recommended["t_high"],
        "m_high": recommended["m_high"],
        "m_clarify": recommended["m_clarify"],
        "m_pattern": recommended["m_pattern"],
        "m_highrisk_pair": recommended["m_highrisk_pair"],
        "baseline_validation_macro_f1_with_clarification_as_failure": baseline_validation_result["all_sample_macro_f1_with_clarification_as_failure"],
        "baseline_source_path": baseline_validation_result["source_path"],
        "validation_policy_success_rate": recommended["validation_policy_success_rate"],
        "max_clarification_rate": args.max_clarification_rate,
        "min_bert_direct_rate": args.min_bert_direct_rate,
        "max_macro_f1_drop": args.max_macro_f1_drop,
        "validation_row": {key: value for key, value in recommended.items() if key not in {"gold", "pred", "clarification_mask", "sample_rows"}},
    }
    with (args.output_dir / "recommended_threshold.json").open("w", encoding="utf-8") as f:
        json.dump(recommended_payload, f, ensure_ascii=False, indent=2)

    summary_lines = [
        "# Cascade Summary",
        "",
        "本摘要中的 BERT/Qwen/clarification latency 均为离线建模常数，只用于相对策略比较，不代表生产 SLA。",
        "test ambiguity set 是 diagnostic/regression set，不是无偏 benchmark。",
        "per_domain_coverage.csv 中的 domain 是 project-level grouped domains，不是数据集天然 domain。",
        "",
        f"- 推荐规则: `t_base={recommended['t_base']:.2f}, t_high={recommended['t_high']:.2f}, m_high={recommended['m_high']:.2f}, m_clarify={recommended['m_clarify']:.2f}, m_pattern={recommended['m_pattern']:.2f}, m_highrisk_pair={recommended['m_highrisk_pair']:.2f}`",
        f"- Validation Qwen macro-F1: `{qwen_validation_macro_f1:.4f}`",
        f"- Validation ambiguity set policy success rate: `{validation_ambiguity_df.attrs.get('policy_success_rate', 0.0):.4f}`",
        f"- Test all-sample accuracy (clarification as failure): `{test_result['all_sample_accuracy_with_clarification_as_failure']:.4f}`",
        f"- Test all-sample macro-F1 (clarification as failure): `{test_result['all_sample_macro_f1_with_clarification_as_failure']:.4f}`",
        f"- Test non-clarified accuracy: `{test_result['non_clarified_accuracy']:.4f}`" if test_result["non_clarified_accuracy"] is not None else "- Test non-clarified accuracy: `N/A`",
        f"- BERT direct rate: `{test_result['bert_direct_rate']:.4f}`",
        f"- Qwen fallback rate: `{test_result['qwen_fallback_rate']:.4f}`",
        f"- Clarification rate: `{test_result['clarification_rate']:.4f}`",
        f"- Modeled avg latency: `{test_result['avg_latency_ms']:.1f} ms`",
        f"- Modeled P99 latency: `{test_result['modeled_p99_latency_ms']:.1f} ms`",
        f"- BERT latency constant source: `project-level modeled constant = {args.bert_latency_ms:.1f} ms (not measured online)`",
        f"- Qwen latency constant source: `eval/evalscope_perf/20260507_020347/intent-qwen3-4b/performance_summary.txt, concurrency=1 avg latency = {args.qwen_latency_ms:.1f} ms`",
        f"- Test ambiguity set policy success rate: `{test_ambiguity_df.attrs.get('policy_success_rate', 0.0):.4f}`",
    ]
    (args.output_dir / "cascade_summary.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "t_base": recommended["t_base"],
                "t_high": recommended["t_high"],
                "all_sample_accuracy_with_clarification_as_failure": test_result["all_sample_accuracy_with_clarification_as_failure"],
                "all_sample_macro_f1_with_clarification_as_failure": test_result["all_sample_macro_f1_with_clarification_as_failure"],
                "bert_direct_rate": test_result["bert_direct_rate"],
                "qwen_fallback_rate": test_result["qwen_fallback_rate"],
                "clarification_rate": test_result["clarification_rate"],
                "validation_policy_success_rate": recommended["validation_policy_success_rate"],
                "test_policy_success_rate": test_ambiguity_df.attrs.get("policy_success_rate", 0.0),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
