from __future__ import annotations

import argparse
import json
from pathlib import Path

from bert_baseline_common import (
    build_eval_arguments,
    build_metrics,
    build_test_predictions,
    ensure_dir,
    load_label_space,
    load_model_and_tokenizer,
    load_split_samples,
    resolve_device,
    resolve_local_bert_model_dir,
    save_comparison_summary,
    save_outputs,
    tokenize_dataset,
    validate_qwen_eval_dir,
)


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Evaluate a trained BERT baseline for intent classification.")
    parser.add_argument(
        "--model-name-or-path",
        default=str(project_root / "outputs" / "bert_baseline"),
        help="Trained model directory or checkpoint path.",
    )
    parser.add_argument(
        "--test-file",
        type=Path,
        default=project_root / "data" / "processed" / "test.jsonl",
        help="Test jsonl file.",
    )
    parser.add_argument(
        "--label-space-file",
        type=Path,
        default=project_root / "data" / "processed" / "label_space.json",
        help="Label space json file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "eval" / "bert_baseline",
        help="Evaluation output directory.",
    )
    parser.add_argument(
        "--qwen-eval-dir",
        type=Path,
        default=project_root / "eval" / "intent_eval_merged",
        help="Qwen evaluation directory used for comparison.",
    )
    parser.add_argument("--max-length", type=int, default=128, help="Tokenizer max length.")
    parser.add_argument("--per-device-eval-batch-size", type=int, default=64, help="Eval batch size.")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="Execution device.")
    parser.add_argument("--max-test-samples", type=int, default=None, help="Optional cap for test samples, useful for dry run.")
    return parser.parse_args()


def main() -> None:
    from transformers import DataCollatorWithPadding, Trainer

    args = parse_args()
    ensure_dir(args.output_dir)
    args.model_name_or_path = resolve_local_bert_model_dir(args.model_name_or_path)

    qwen_metrics = None
    qwen_confusion_df = None
    if args.max_test_samples is None:
        qwen_metrics, qwen_confusion_df = validate_qwen_eval_dir(args.qwen_eval_dir)

    label_space = load_label_space(args.label_space_file)
    label2id = {label: index for index, label in enumerate(label_space)}
    id2label = {index: label for label, index in label2id.items()}

    test_samples, test_dataset = load_split_samples(args.test_file, "test", label2id, args.max_test_samples)
    if not test_samples:
        raise ValueError("test split must be non-empty")

    if qwen_metrics is not None and len(test_samples) != int(qwen_metrics["num_samples"]):
        raise ValueError(
            f"BERT test sample count {len(test_samples)} does not match Qwen sample count {qwen_metrics['num_samples']}; "
            "refuse to generate comparison summary."
        )

    device = resolve_device(args.device)
    model, tokenizer = load_model_and_tokenizer(args.model_name_or_path)
    test_dataset = tokenize_dataset(test_dataset, tokenizer, args.max_length)

    trainer = Trainer(
        model=model,
        args=build_eval_arguments(args.output_dir, args.per_device_eval_batch_size, device),
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
    )

    prediction_output = trainer.predict(test_dataset, metric_key_prefix="test")
    predictions = build_test_predictions(prediction_output, test_samples, id2label)
    metrics, confusion_df, per_intent_df = build_metrics(predictions, label_space)
    save_outputs(args.output_dir, predictions, metrics, confusion_df, per_intent_df)

    comparison_generated = False
    if qwen_metrics is not None and qwen_confusion_df is not None:
        save_comparison_summary(args.output_dir, metrics, confusion_df, qwen_metrics, qwen_confusion_df)
        comparison_generated = True

    print(
        json.dumps(
            {
                "model_name_or_path": str(args.model_name_or_path),
                "output_dir": str(args.output_dir),
                "num_test_samples": len(test_samples),
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "weighted_f1": metrics["weighted_f1"],
                "comparison_summary_generated": comparison_generated,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
