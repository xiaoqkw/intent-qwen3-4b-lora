import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import pandas as pd
import torch
from peft import PeftModel
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from transformers import AutoModelForCausalLM, AutoTokenizer

from llamafactory.data import get_template_and_fix_tokenizer
from llamafactory.hparams.data_args import DataArguments


@dataclass
class Sample:
    system: str
    user: str
    gold_intent: str


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Evaluate intent classification model on OpenAI-messages JSONL.")
    parser.add_argument(
        "--model-name-or-path",
        type=str,
        required=True,
        help="Base model path or hub id. Use merged model path for merged checkpoints.",
    )
    parser.add_argument(
        "--adapter-name-or-path",
        type=str,
        default=None,
        help="Optional LoRA adapter path. Leave empty if evaluating merged model.",
    )
    parser.add_argument(
        "--test-file",
        type=Path,
        default=project_root / "data" / "processed" / "test.jsonl",
        help="Path to test jsonl file.",
    )
    parser.add_argument(
        "--label-space-file",
        type=Path,
        default=project_root / "data" / "processed" / "label_space.json",
        help="Path to label space json file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "eval" / "intent_eval",
        help="Directory to save metrics and predictions.",
    )
    parser.add_argument(
        "--template",
        type=str,
        default="qwen3_nothink",
        help="LLaMA-Factory template name. Keep consistent with training.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Generation batch size.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=64,
        help="Maximum new tokens for generation.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device: auto/cpu/cuda.",
    )
    parser.add_argument(
        "--torch-dtype",
        choices=["auto", "float16", "bfloat16", "float32"],
        default="auto",
        help="Torch dtype for loading model.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional number of evaluation samples for quick debugging.",
    )
    return parser.parse_args()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_label_space(label_space_file: Path) -> List[str]:
    with label_space_file.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    return payload["label_space"]


def load_samples(test_file: Path, limit: Optional[int] = None) -> List[Sample]:
    samples: List[Sample] = []
    with test_file.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if limit is not None and idx >= limit:
                break
            record = json.loads(line)
            messages = record["messages"]
            system_msg = ""
            user_msg = ""
            assistant_msg = ""
            for msg in messages:
                if msg["role"] == "system":
                    system_msg = msg["content"]
                elif msg["role"] == "user":
                    user_msg = msg["content"]
                elif msg["role"] == "assistant":
                    assistant_msg = msg["content"]
            gold_intent = json.loads(assistant_msg)["intent"]
            samples.append(Sample(system=system_msg, user=user_msg, gold_intent=gold_intent))
    return samples


def get_dtype(dtype_name: str) -> Optional[torch.dtype]:
    mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    return mapping.get(dtype_name)


def resolve_device(device_arg: str) -> str:
    if device_arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device_arg


def load_model_and_tokenizer(
    model_name_or_path: str,
    adapter_name_or_path: Optional[str],
    template_name: str,
    device: str,
    torch_dtype_name: str,
):
    torch_dtype = get_dtype(torch_dtype_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=False, trust_remote_code=True)
    data_args = DataArguments(template=template_name, enable_thinking=False)
    template = get_template_and_fix_tokenizer(tokenizer, data_args)

    model_kwargs: Dict[str, Any] = {"trust_remote_code": True}
    if torch_dtype is not None:
        model_kwargs["torch_dtype"] = torch_dtype
    if device == "cuda":
        model_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **model_kwargs)
    if adapter_name_or_path:
        model = PeftModel.from_pretrained(model, adapter_name_or_path)

    if device == "cpu":
        model = model.to("cpu")

    model.eval()
    return model, tokenizer, template


def build_messages(sample: Sample) -> List[Dict[str, str]]:
    messages: List[Dict[str, str]] = []
    if sample.system:
        messages.append({"role": "system", "content": sample.system})
    messages.append({"role": "user", "content": sample.user})
    return messages


def render_prompt(tokenizer, template, messages: List[Dict[str, str]]) -> str:
    if tokenizer.chat_template:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    system = None
    conversation_messages: List[Dict[str, str]] = []
    for message in messages:
        if message["role"] == "system":
            system = message["content"]
        else:
            conversation_messages.append(message)

    prompt_ids, _ = template.encode_oneturn(
        tokenizer,
        conversation_messages + [{"role": "assistant", "content": ""}],
        system=system,
    )
    return tokenizer.decode(prompt_ids, skip_special_tokens=False)


def batched(items: List[Any], batch_size: int) -> List[List[Any]]:
    return [items[i : i + batch_size] for i in range(0, len(items), batch_size)]


def extract_json_intent(text: str) -> Optional[str]:
    text = text.strip()
    try:
        payload = json.loads(text)
        if isinstance(payload, dict) and "intent" in payload:
            return str(payload["intent"]).strip()
    except json.JSONDecodeError:
        pass

    match = re.search(r'"intent"\s*:\s*"([^"]+)"', text)
    if match:
        return match.group(1).strip()

    fenced = re.search(r"\{.*?\}", text, flags=re.DOTALL)
    if fenced:
        try:
            payload = json.loads(fenced.group(0))
            if isinstance(payload, dict) and "intent" in payload:
                return str(payload["intent"]).strip()
        except json.JSONDecodeError:
            pass

    return None


def normalize_prediction(pred_intent: Optional[str], label_space: List[str]) -> str:
    if pred_intent in label_space:
        return pred_intent

    if pred_intent is None:
        return "__PARSE_ERROR__"

    lowered_map = {label.lower(): label for label in label_space}
    lowered_pred = pred_intent.lower()
    if lowered_pred in lowered_map:
        return lowered_map[lowered_pred]

    canonical_pred = lowered_pred.replace(" ", "").replace("_", "").replace("-", "")
    for label in label_space:
        canonical_label = label.lower().replace(" ", "").replace("_", "").replace("-", "")
        if canonical_pred == canonical_label:
            return label

    return "__UNKNOWN_LABEL__"


def generate_predictions(
    model,
    tokenizer,
    template,
    samples: List[Sample],
    label_space: List[str],
    batch_size: int,
    max_new_tokens: int,
    device: str,
) -> List[Dict[str, Any]]:
    predictions: List[Dict[str, Any]] = []
    prompt_texts = [render_prompt(tokenizer, template, build_messages(sample)) for sample in samples]

    for batch_indices in batched(list(range(len(samples))), batch_size):
        batch_prompts = [prompt_texts[i] for i in batch_indices]
        encoded = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        if device == "cuda":
            encoded = {k: v.to(model.device) for k, v in encoded.items()}

        with torch.no_grad():
            outputs = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        input_len = encoded["input_ids"].shape[1]
        decoded = tokenizer.batch_decode(outputs[:, input_len:], skip_special_tokens=True)
        for idx, generated_text in zip(batch_indices, decoded):
            parsed_intent = extract_json_intent(generated_text)
            normalized_intent = normalize_prediction(parsed_intent, label_space)
            sample = samples[idx]
            predictions.append(
                {
                    "index": idx,
                    "user": sample.user,
                    "gold_intent": sample.gold_intent,
                    "raw_prediction": generated_text,
                    "parsed_intent": parsed_intent,
                    "predicted_intent": normalized_intent,
                    "is_correct": normalized_intent == sample.gold_intent,
                }
            )

    return predictions


def build_metrics(
    predictions: List[Dict[str, Any]], label_space: List[str]
) -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame]:
    gold = [item["gold_intent"] for item in predictions]
    pred = [item["predicted_intent"] for item in predictions]
    intent_exact_match_accuracy = accuracy_score(gold, pred)
    macro_f1 = f1_score(gold, pred, labels=label_space, average="macro", zero_division=0)
    report = classification_report(gold, pred, labels=label_space, output_dict=True, zero_division=0)
    per_intent_metrics = {
        label: {
            "precision": report[label]["precision"],
            "recall": report[label]["recall"],
            "f1": report[label]["f1-score"],
            "support": report[label]["support"],
        }
        for label in label_space
    }
    per_intent_df = pd.DataFrame.from_dict(per_intent_metrics, orient="index")
    per_intent_df.index.name = "intent"

    matrix_labels = label_space + [label for label in ["__PARSE_ERROR__", "__UNKNOWN_LABEL__"] if label in pred]
    matrix = confusion_matrix(gold, pred, labels=matrix_labels)
    confusion_df = pd.DataFrame(matrix, index=matrix_labels, columns=matrix_labels)
    confusion_df.index.name = "gold_intent"
    confusion_df.columns.name = "predicted_intent"

    error_counter = Counter(item["predicted_intent"] for item in predictions if not item["is_correct"])
    metrics = {
        "num_samples": len(predictions),
        "intent_exact_match_accuracy": intent_exact_match_accuracy,
        "accuracy": intent_exact_match_accuracy,
        "macro_f1": macro_f1,
        "labels": label_space,
        "per_intent_metrics": per_intent_metrics,
        "classification_report": report,
        "prediction_error_breakdown": dict(error_counter),
    }
    return metrics, confusion_df, per_intent_df


def save_outputs(
    output_dir: Path,
    predictions: List[Dict[str, Any]],
    metrics: Dict[str, Any],
    confusion_df: pd.DataFrame,
    per_intent_df: pd.DataFrame,
) -> None:
    ensure_dir(output_dir)
    predictions_path = output_dir / "predictions.jsonl"
    with predictions_path.open("w", encoding="utf-8") as f:
        for item in predictions:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    with (output_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    confusion_df.to_csv(output_dir / "confusion_matrix.csv", encoding="utf-8-sig")
    per_intent_df.to_csv(output_dir / "per_intent_metrics.csv", encoding="utf-8-sig")
    save_confusion_matrix_heatmap(confusion_df, output_dir / "confusion_matrix.png")
    save_bottom_f1_bar_chart(per_intent_df, output_dir / "per_intent_f1_bottom.png")

    summary = {
        "intent_exact_match_accuracy": metrics["intent_exact_match_accuracy"],
        "macro_f1": metrics["macro_f1"],
        "num_samples": metrics["num_samples"],
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


def save_confusion_matrix_heatmap(confusion_df: pd.DataFrame, output_path: Path) -> None:
    num_labels = len(confusion_df.index)
    fig_width = max(10, num_labels * 0.6)
    fig_height = max(8, num_labels * 0.5)

    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    image = ax.imshow(confusion_df.values, cmap="Blues", aspect="auto")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(num_labels))
    ax.set_yticks(range(num_labels))
    ax.set_xticklabels(confusion_df.columns, rotation=45, ha="right")
    ax.set_yticklabels(confusion_df.index)
    ax.set_xlabel("Predicted intent")
    ax.set_ylabel("Gold intent")
    ax.set_title("Intent Confusion Matrix")

    max_value = confusion_df.values.max() if confusion_df.values.size else 0
    threshold = max_value / 2 if max_value else 0
    for row_idx in range(num_labels):
        for col_idx in range(num_labels):
            value = int(confusion_df.iat[row_idx, col_idx])
            color = "white" if value > threshold else "black"
            ax.text(col_idx, row_idx, str(value), ha="center", va="center", color=color, fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_bottom_f1_bar_chart(per_intent_df: pd.DataFrame, output_path: Path, top_k: int = 20) -> None:
    if per_intent_df.empty:
        return

    plot_df = per_intent_df.sort_values(["f1", "support", "intent"], ascending=[True, True, True]).head(top_k).copy()
    plot_df = plot_df.reset_index()

    fig_height = max(6, len(plot_df) * 0.45)
    fig, ax = plt.subplots(figsize=(12, fig_height))
    bars = ax.barh(plot_df["intent"], plot_df["f1"], color="#4C78A8")

    ax.set_xlim(0, 1)
    ax.set_xlabel("F1")
    ax.set_ylabel("Intent")
    ax.set_title(f"Bottom {len(plot_df)} Intent F1 Scores")

    for bar, (_, row) in zip(bars, plot_df.iterrows()):
        f1_value = float(row["f1"])
        support_value = int(row["support"])
        text_x = min(f1_value + 0.01, 0.98)
        ax.text(text_x, bar.get_y() + bar.get_height() / 2, f"{f1_value:.3f}  n={support_value}", va="center", fontsize=9)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    label_space = load_label_space(args.label_space_file)
    samples = load_samples(args.test_file, limit=args.limit)
    device = resolve_device(args.device)

    model, tokenizer, template = load_model_and_tokenizer(
        model_name_or_path=args.model_name_or_path,
        adapter_name_or_path=args.adapter_name_or_path,
        template_name=args.template,
        device=device,
        torch_dtype_name=args.torch_dtype,
    )

    predictions = generate_predictions(
        model=model,
        tokenizer=tokenizer,
        template=template,
        samples=samples,
        label_space=label_space,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        device=device,
    )
    metrics, confusion_df, per_intent_df = build_metrics(predictions, label_space)
    save_outputs(args.output_dir, predictions, metrics, confusion_df, per_intent_df)

    print(
        json.dumps(
            {
                "num_samples": metrics["num_samples"],
                "intent_exact_match_accuracy": metrics["intent_exact_match_accuracy"],
                "macro_f1": metrics["macro_f1"],
                "output_dir": str(args.output_dir),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
