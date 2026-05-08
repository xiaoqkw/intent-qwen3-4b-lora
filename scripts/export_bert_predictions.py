from __future__ import annotations

import argparse
import json
from pathlib import Path

from bert_baseline_common import (
    build_eval_arguments,
    build_prediction_export,
    ensure_dir,
    load_label_space,
    load_model_and_tokenizer,
    load_split_samples,
    resolve_device,
    resolve_local_bert_model_dir,
    save_prediction_export,
    tokenize_dataset,
)


def default_bert_model_dir(project_root: Path) -> str:
    best_dir = project_root / "outputs" / "bert_baseline_best"
    if best_dir.exists():
        return str(best_dir)
    return str(project_root / "outputs" / "bert_baseline")


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Export BERT logits/probabilities for a split.")
    parser.add_argument(
        "--model-name-or-path",
        default=default_bert_model_dir(project_root),
        help="Trained model directory or checkpoint path.",
    )
    parser.add_argument("--input-file", type=Path, required=True, help="Input split jsonl file.")
    parser.add_argument("--label-space-file", type=Path, default=project_root / "data" / "processed" / "label_space.json")
    parser.add_argument("--split-name", required=True, help="Split name, e.g. validation or test.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for exported predictions.")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=64)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--max-samples", type=int, default=None, help="Optional sample cap for dry run.")
    return parser.parse_args()


def main() -> None:
    from transformers import DataCollatorWithPadding, Trainer

    args = parse_args()
    ensure_dir(args.output_dir)
    args.model_name_or_path = resolve_local_bert_model_dir(args.model_name_or_path)

    label_space = load_label_space(args.label_space_file)
    label2id = {label: index for index, label in enumerate(label_space)}
    id2label = {index: label for label, index in label2id.items()}

    samples, dataset = load_split_samples(args.input_file, args.split_name, label2id, args.max_samples)
    if not samples:
        raise ValueError(f"{args.split_name} split must be non-empty")

    device = resolve_device(args.device)
    model, tokenizer = load_model_and_tokenizer(args.model_name_or_path)
    dataset = tokenize_dataset(dataset, tokenizer, args.max_length)

    trainer = Trainer(
        model=model,
        args=build_eval_arguments(args.output_dir, args.per_device_eval_batch_size, device),
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
    )
    prediction_output = trainer.predict(dataset, metric_key_prefix=args.split_name)
    metadata, logits, probabilities = build_prediction_export(prediction_output, samples, id2label)
    save_prediction_export(args.output_dir, metadata, logits, probabilities, args.split_name, label_space)

    print(
        json.dumps(
            {
                "model_name_or_path": str(args.model_name_or_path),
                "input_file": str(args.input_file),
                "split_name": args.split_name,
                "output_dir": str(args.output_dir),
                "num_samples": len(metadata),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
