from __future__ import annotations

import json
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple


USER_PROMPT_PREFIX = "请识别这句话的意图类别：\n"
KEY_INTENTS = [
    "general_quirky",
    "calendar_query",
    "qa_factoid",
    "news_query",
    "recommendation_locations",
    "takeaway_order",
]


def sanitize_thread_env() -> None:
    value = os.environ.get("OMP_NUM_THREADS")
    if value is None:
        return
    try:
        parsed = int(value)
    except ValueError:
        os.environ["OMP_NUM_THREADS"] = "1"
        return
    if parsed < 1:
        os.environ["OMP_NUM_THREADS"] = "1"


def sanitize_hf_endpoint() -> None:
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")


sanitize_thread_env()
sanitize_hf_endpoint()


@dataclass
class Sample:
    index: int
    user: str
    gold_intent: str


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_label_space(label_space_file: Path) -> List[str]:
    with label_space_file.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    return payload["label_space"]


def extract_messages(record: Dict[str, Any]) -> Tuple[str, str]:
    user_content = ""
    assistant_content = ""
    for message in record.get("messages", []):
        if message.get("role") == "user":
            user_content = message.get("content", "")
        elif message.get("role") == "assistant":
            assistant_content = message.get("content", "")
    if not user_content:
        raise ValueError("sample is missing user message")
    if not assistant_content:
        raise ValueError("sample is missing assistant message")
    return user_content, assistant_content


def parse_user_text(user_content: str, split_name: str, sample_index: int) -> str:
    if not user_content.startswith(USER_PROMPT_PREFIX):
        raise ValueError(
            f"{split_name} sample #{sample_index} has unexpected user prompt format: "
            f"{user_content[:80]!r}"
        )
    text = user_content[len(USER_PROMPT_PREFIX) :].strip()
    if not text:
        raise ValueError(f"{split_name} sample #{sample_index} becomes empty after stripping prompt prefix")
    return text


def parse_gold_intent(assistant_content: str, split_name: str, sample_index: int) -> str:
    try:
        payload = json.loads(assistant_content)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{split_name} sample #{sample_index} has invalid assistant JSON") from exc

    intent = payload.get("intent")
    if not isinstance(intent, str) or not intent.strip():
        raise ValueError(f"{split_name} sample #{sample_index} has invalid intent field")
    return intent.strip()


def load_split_samples(
    split_file: Path,
    split_name: str,
    label2id: Dict[str, int],
    max_samples: int | None,
) -> Tuple[List[Sample], "Dataset"]:
    from datasets import Dataset

    rows: List[Dict[str, Any]] = []
    samples: List[Sample] = []
    with split_file.open("r", encoding="utf-8") as f:
        for index, line in enumerate(f):
            if max_samples is not None and index >= max_samples:
                break
            record = json.loads(line)
            user_content, assistant_content = extract_messages(record)
            user_text = parse_user_text(user_content, split_name, index)
            gold_intent = parse_gold_intent(assistant_content, split_name, index)
            if gold_intent not in label2id:
                raise ValueError(f"{split_name} sample #{index} uses unknown intent label: {gold_intent}")
            rows.append({"text": user_text, "labels": label2id[gold_intent]})
            samples.append(Sample(index=index, user=user_text, gold_intent=gold_intent))
    return samples, Dataset.from_list(rows)


def tokenize_dataset(dataset: "Dataset", tokenizer: Any, max_length: int) -> "Dataset":
    def preprocess(batch: Dict[str, List[Any]]) -> Dict[str, Any]:
        return tokenizer(batch["text"], truncation=True, max_length=max_length)

    tokenized = dataset.map(preprocess, batched=True, desc="Tokenizing dataset")
    return tokenized.remove_columns(["text"])


def ensure_tensorboard_available() -> None:
    try:
        import tensorboard  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "tensorboard is required because this script logs to /root/tf-logs. "
            "Install it in the current environment first."
        ) from exc


def resolve_device(device_arg: str) -> str:
    import torch

    if device_arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device_arg


def resolve_precision_flags(device: str) -> Dict[str, bool]:
    import torch

    if device != "cuda":
        return {"bf16": False, "fp16": False}
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return {"bf16": True, "fp16": False}
    return {"bf16": False, "fp16": True}


def build_compute_metrics(label_space: Sequence[str]):
    import numpy as np
    from sklearn.metrics import accuracy_score, f1_score

    def compute_metrics(eval_pred: Any) -> Dict[str, float]:
        logits = eval_pred.predictions[0] if isinstance(eval_pred.predictions, tuple) else eval_pred.predictions
        predictions = np.argmax(logits, axis=-1)
        labels = eval_pred.label_ids
        label_ids = list(range(len(label_space)))
        return {
            "accuracy": accuracy_score(labels, predictions),
            "macro_f1": f1_score(labels, predictions, average="macro", labels=label_ids, zero_division=0),
            "weighted_f1": f1_score(labels, predictions, average="weighted", labels=label_ids, zero_division=0),
        }

    return compute_metrics


def build_training_arguments(
    output_dir: Path,
    logging_dir: Path,
    per_device_train_batch_size: int,
    per_device_eval_batch_size: int,
    gradient_accumulation_steps: int,
    learning_rate: float,
    weight_decay: float,
    num_train_epochs: float,
    warmup_ratio: float,
    max_grad_norm: float,
    save_total_limit: int,
    seed: int,
    dataloader_num_workers: int,
    eval_steps: int,
    save_steps: int,
    logging_steps: int,
    device: str,
) -> "TrainingArguments":
    from transformers import TrainingArguments

    ensure_dir(output_dir)
    ensure_dir(logging_dir)
    precision_flags = resolve_precision_flags(device)
    os.environ.setdefault("TENSORBOARD_LOGGING_DIR", str(logging_dir))
    warmup_steps = max(1, int(num_train_epochs * eval_steps * warmup_ratio))

    return TrainingArguments(
        output_dir=str(output_dir),
        do_train=True,
        do_eval=True,
        eval_strategy="steps",
        save_strategy="steps",
        logging_strategy="steps",
        eval_steps=eval_steps,
        save_steps=save_steps,
        logging_steps=logging_steps,
        logging_first_step=True,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_eval_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        num_train_epochs=num_train_epochs,
        warmup_steps=warmup_steps,
        lr_scheduler_type="linear",
        max_grad_norm=max_grad_norm,
        save_total_limit=save_total_limit,
        seed=seed,
        data_seed=seed,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        report_to=["tensorboard"],
        dataloader_num_workers=dataloader_num_workers,
        remove_unused_columns=True,
        bf16=precision_flags["bf16"],
        fp16=precision_flags["fp16"],
        use_cpu=(device == "cpu"),
    )


def build_eval_arguments(output_dir: Path, per_device_eval_batch_size: int, device: str) -> "TrainingArguments":
    from transformers import TrainingArguments

    ensure_dir(output_dir)
    precision_flags = resolve_precision_flags(device)
    return TrainingArguments(
        output_dir=str(output_dir),
        do_predict=True,
        per_device_eval_batch_size=per_device_eval_batch_size,
        remove_unused_columns=True,
        bf16=precision_flags["bf16"],
        fp16=precision_flags["fp16"],
        report_to=[],
        use_cpu=(device == "cpu"),
    )


def load_model_and_tokenizer(model_name_or_path: str, num_labels: int | None = None, id2label: Dict[int, str] | None = None):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    resolved_model_name_or_path = resolve_local_bert_model_dir(model_name_or_path)

    tokenizer = AutoTokenizer.from_pretrained(resolved_model_name_or_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token

    model_kwargs: Dict[str, Any] = {}
    if num_labels is not None:
        model_kwargs["num_labels"] = num_labels
    if id2label is not None:
        model_kwargs["id2label"] = id2label
        model_kwargs["label2id"] = {label: idx for idx, label in id2label.items()}
    model = AutoModelForSequenceClassification.from_pretrained(resolved_model_name_or_path, **model_kwargs)

    if getattr(model.config, "pad_token_id", None) is None and tokenizer.pad_token_id is not None:
        model.config.pad_token_id = tokenizer.pad_token_id
    return model, tokenizer


def resolve_local_bert_model_dir(model_name_or_path: str) -> str:
    path = Path(model_name_or_path)
    if path.exists():
        return str(path)

    if path.name == "bert_baseline_best":
        fallback = path.with_name("bert_baseline")
        if fallback.exists():
            return str(fallback)

    return model_name_or_path


def build_test_predictions(
    prediction_output: Any,
    samples: Sequence[Sample],
    id2label: Dict[int, str],
) -> List[Dict[str, Any]]:
    import torch

    logits = prediction_output.predictions[0] if isinstance(prediction_output.predictions, tuple) else prediction_output.predictions
    probabilities = torch.softmax(torch.tensor(logits), dim=-1).numpy()
    predicted_ids = probabilities.argmax(axis=-1)
    confidences = probabilities.max(axis=-1)

    predictions: List[Dict[str, Any]] = []
    for sample, predicted_id, confidence in zip(samples, predicted_ids, confidences):
        predicted_intent = id2label[int(predicted_id)]
        predictions.append(
            {
                "index": sample.index,
                "user": sample.user,
                "gold_intent": sample.gold_intent,
                "predicted_intent": predicted_intent,
                "confidence": float(confidence),
                "is_correct": predicted_intent == sample.gold_intent,
            }
        )
    return predictions


def build_prediction_export(
    prediction_output: Any,
    samples: Sequence[Sample],
    id2label: Dict[int, str],
) -> Tuple[List[Dict[str, Any]], "np.ndarray", "np.ndarray"]:
    import numpy as np
    import torch

    logits = prediction_output.predictions[0] if isinstance(prediction_output.predictions, tuple) else prediction_output.predictions
    logits = np.asarray(logits, dtype=np.float32)
    probabilities = torch.softmax(torch.tensor(logits), dim=-1).numpy()
    predicted_ids = probabilities.argmax(axis=-1)
    confidences = probabilities.max(axis=-1)
    sorted_ids = np.argsort(probabilities, axis=1)[:, ::-1]
    top2_ids = sorted_ids[:, 1]
    top2_confidences = probabilities[np.arange(len(probabilities)), top2_ids]

    metadata: List[Dict[str, Any]] = []
    for sample, predicted_id, confidence, top2_id, top2_confidence in zip(
        samples,
        predicted_ids,
        confidences,
        top2_ids,
        top2_confidences,
    ):
        predicted_intent = id2label[int(predicted_id)]
        top2_intent = id2label[int(top2_id)]
        metadata.append(
            {
                "index": sample.index,
                "user": sample.user,
                "gold_intent": sample.gold_intent,
                "predicted_intent": predicted_intent,
                "confidence_raw": float(confidence),
                "top1_label": predicted_intent,
                "top2_label": top2_intent,
                "top1_confidence_raw": float(confidence),
                "top2_confidence_raw": float(top2_confidence),
                "top2_margin_raw": float(confidence - top2_confidence),
                "is_correct": predicted_intent == sample.gold_intent,
            }
        )
    return metadata, logits, probabilities.astype(np.float32)


def build_metrics(
    predictions: List[Dict[str, Any]],
    label_space: List[str],
) -> Tuple[Dict[str, Any], "pd.DataFrame", "pd.DataFrame"]:
    import pandas as pd
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

    gold = [item["gold_intent"] for item in predictions]
    pred = [item["predicted_intent"] for item in predictions]
    report = classification_report(gold, pred, labels=label_space, output_dict=True, zero_division=0)
    accuracy = accuracy_score(gold, pred)
    macro_f1 = f1_score(gold, pred, labels=label_space, average="macro", zero_division=0)
    weighted_f1 = f1_score(gold, pred, labels=label_space, average="weighted", zero_division=0)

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

    matrix = confusion_matrix(gold, pred, labels=label_space)
    confusion_df = pd.DataFrame(matrix, index=label_space, columns=label_space)
    confusion_df.index.name = "gold_intent"
    confusion_df.columns.name = "predicted_intent"

    error_counter = Counter(item["predicted_intent"] for item in predictions if not item["is_correct"])
    metrics = {
        "num_samples": len(predictions),
        "intent_exact_match_accuracy": accuracy,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "labels": label_space,
        "per_intent_metrics": per_intent_metrics,
        "classification_report": report,
        "prediction_error_breakdown": dict(error_counter),
    }
    return metrics, confusion_df, per_intent_df


def save_confusion_matrix_heatmap(confusion_df: "pd.DataFrame", output_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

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


def save_bottom_f1_bar_chart(per_intent_df: "pd.DataFrame", output_path: Path, top_k: int = 20) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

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


def save_outputs(
    output_dir: Path,
    predictions: List[Dict[str, Any]],
    metrics: Dict[str, Any],
    confusion_df: "pd.DataFrame",
    per_intent_df: "pd.DataFrame",
) -> None:
    ensure_dir(output_dir)
    with (output_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for item in predictions:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    with (output_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    summary = {
        "intent_exact_match_accuracy": metrics["intent_exact_match_accuracy"],
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "weighted_f1": metrics["weighted_f1"],
        "num_samples": metrics["num_samples"],
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    confusion_df.to_csv(output_dir / "confusion_matrix.csv", encoding="utf-8-sig")
    per_intent_df.to_csv(output_dir / "per_intent_metrics.csv", encoding="utf-8-sig")
    save_confusion_matrix_heatmap(confusion_df, output_dir / "confusion_matrix.png")
    save_bottom_f1_bar_chart(per_intent_df, output_dir / "per_intent_f1_bottom.png")


def save_prediction_export(
    output_dir: Path,
    metadata: List[Dict[str, Any]],
    logits: "np.ndarray",
    probabilities: "np.ndarray",
    split_name: str,
    label_space: List[str],
) -> None:
    import numpy as np

    ensure_dir(output_dir)
    with (output_dir / "metadata.jsonl").open("w", encoding="utf-8") as f:
        for row in metadata:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    np.save(output_dir / "logits.npy", logits)
    np.save(output_dir / "probabilities.npy", probabilities)
    summary = {
        "split_name": split_name,
        "num_samples": len(metadata),
        "num_labels": len(label_space),
        "label_space": label_space,
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


def weighted_f1_from_metrics(metrics: Dict[str, Any]) -> float:
    weighted_f1 = metrics.get("weighted_f1")
    if isinstance(weighted_f1, (float, int)):
        return float(weighted_f1)

    report = metrics.get("classification_report")
    if isinstance(report, dict):
        weighted_avg = report.get("weighted avg")
        if isinstance(weighted_avg, dict):
            score = weighted_avg.get("f1-score")
            if isinstance(score, (float, int)):
                return float(score)

    per_intent_metrics = metrics.get("per_intent_metrics", {})
    numerator = 0.0
    denominator = 0.0
    for values in per_intent_metrics.values():
        if not isinstance(values, dict):
            continue
        f1_value = values.get("f1")
        support = values.get("support")
        if isinstance(f1_value, (float, int)) and isinstance(support, (float, int)):
            numerator += float(f1_value) * float(support)
            denominator += float(support)
    if denominator == 0:
        raise ValueError("unable to derive weighted_f1 from Qwen metrics")
    return numerator / denominator


def load_qwen_metrics(qwen_eval_dir: Path) -> Dict[str, Any]:
    metrics_path = qwen_eval_dir / "metrics.json"
    with metrics_path.open("r", encoding="utf-8") as f:
        metrics = json.load(f)
    metrics["weighted_f1"] = weighted_f1_from_metrics(metrics)
    return metrics


def load_confusion_df(csv_path: Path) -> "pd.DataFrame":
    import pandas as pd

    return pd.read_csv(csv_path, index_col=0)


def validate_qwen_eval_dir(qwen_eval_dir: Path) -> Tuple[Dict[str, Any], "pd.DataFrame"]:
    metrics_path = qwen_eval_dir / "metrics.json"
    confusion_path = qwen_eval_dir / "confusion_matrix.csv"
    if not metrics_path.exists():
        raise FileNotFoundError(f"Qwen metrics file not found: {metrics_path}")
    if not confusion_path.exists():
        raise FileNotFoundError(f"Qwen confusion matrix not found: {confusion_path}")

    qwen_metrics = load_qwen_metrics(qwen_eval_dir)
    qwen_confusion_df = load_confusion_df(confusion_path)
    return qwen_metrics, qwen_confusion_df


def top_confusion_pairs(confusion_df: "pd.DataFrame", top_k: int = 10) -> List[Tuple[str, str, int]]:
    pairs: List[Tuple[str, str, int]] = []
    for gold_label in confusion_df.index:
        for pred_label in confusion_df.columns:
            if gold_label == pred_label:
                continue
            count = int(confusion_df.at[gold_label, pred_label])
            if count > 0:
                pairs.append((gold_label, pred_label, count))
    pairs.sort(key=lambda item: (-item[2], item[0], item[1]))
    return pairs[:top_k]


def format_metric(value: float) -> str:
    return f"{value:.4f}"


def build_conclusion(bert_metrics: Dict[str, Any], qwen_metrics: Dict[str, Any]) -> str:
    qwen_macro_gain = float(qwen_metrics["macro_f1"]) - float(bert_metrics["macro_f1"])
    qwen_boundary_wins = 0
    for intent in KEY_INTENTS:
        bert_f1 = float(bert_metrics["per_intent_metrics"][intent]["f1"])
        qwen_f1 = float(qwen_metrics["per_intent_metrics"][intent]["f1"])
        if qwen_f1 - bert_f1 >= 0.03:
            qwen_boundary_wins += 1

    if qwen_macro_gain >= 0.01 or qwen_boundary_wins >= 3:
        return (
            "Qwen3-LoRA 在整体 macro-F1 或关键边界类上展现出实质收益，"
            "继续保留大模型微调是有技术意义的；它不只是统一接口方案，也确实改善了模糊意图判别。"
        )
    if abs(qwen_macro_gain) < 0.01 and qwen_boundary_wins < 3:
        return (
            "该任务仍主要体现为封闭标签分类，BERT baseline 已具备较高性价比；"
            "Qwen3-LoRA 的主要价值更偏向统一生成式接口、后续多任务扩展和技能路由集成。"
        )
    return (
        "BERT 在总体分类效率上更有优势，但 Qwen3-LoRA 仍可能在部分边界类上更稳；"
        "是否继续做大模型微调，应取决于产品是否需要统一生成式接口以及对模糊意图的额外鲁棒性。"
    )


def write_markdown_table(headers: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def save_comparison_summary(
    output_dir: Path,
    bert_metrics: Dict[str, Any],
    bert_confusion_df: "pd.DataFrame",
    qwen_metrics: Dict[str, Any],
    qwen_confusion_df: "pd.DataFrame",
) -> None:
    overall_rows = []
    for metric_name in ("accuracy", "macro_f1", "weighted_f1"):
        bert_value = float(bert_metrics[metric_name])
        qwen_value = float(qwen_metrics[metric_name])
        overall_rows.append(
            [
                metric_name,
                format_metric(bert_value),
                format_metric(qwen_value),
                format_metric(qwen_value - bert_value),
            ]
        )
    overall_rows.append(
        [
            "num_samples",
            str(int(bert_metrics["num_samples"])),
            str(int(qwen_metrics["num_samples"])),
            str(int(qwen_metrics["num_samples"]) - int(bert_metrics["num_samples"])),
        ]
    )

    key_intent_rows = []
    for intent in KEY_INTENTS:
        bert_f1 = float(bert_metrics["per_intent_metrics"][intent]["f1"])
        qwen_f1 = float(qwen_metrics["per_intent_metrics"][intent]["f1"])
        key_intent_rows.append([intent, format_metric(bert_f1), format_metric(qwen_f1), format_metric(qwen_f1 - bert_f1)])

    bert_pairs = top_confusion_pairs(bert_confusion_df)
    qwen_pairs = top_confusion_pairs(qwen_confusion_df)
    max_len = max(len(bert_pairs), len(qwen_pairs))
    confusion_rows = []
    for idx in range(max_len):
        bert_pair = bert_pairs[idx] if idx < len(bert_pairs) else ("-", "-", 0)
        qwen_pair = qwen_pairs[idx] if idx < len(qwen_pairs) else ("-", "-", 0)
        confusion_rows.append(
            [
                f"{bert_pair[0]} -> {bert_pair[1]}",
                str(bert_pair[2]) if bert_pair[2] else "-",
                f"{qwen_pair[0]} -> {qwen_pair[1]}",
                str(qwen_pair[2]) if qwen_pair[2] else "-",
            ]
        )

    conclusion = build_conclusion(bert_metrics, qwen_metrics)
    content = "\n\n".join(
        [
            "# BERT vs Qwen3-LoRA Comparison",
            "## Overall Metrics\n" + write_markdown_table(
                ["metric", "bert_baseline", "qwen3_lora", "qwen_minus_bert"],
                overall_rows,
            ),
            "## Key Boundary Intents\n" + write_markdown_table(
                ["intent", "bert_f1", "qwen_f1", "qwen_minus_bert"],
                key_intent_rows,
            ),
            "## Top Confusion Pairs\n" + write_markdown_table(
                ["bert_pair", "bert_count", "qwen_pair", "qwen_count"],
                confusion_rows,
            ),
            "## Conclusion\n" + conclusion,
        ]
    )
    with (output_dir / "comparison_summary.md").open("w", encoding="utf-8") as f:
        f.write(content + "\n")
