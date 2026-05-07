from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from bert_baseline_common import (
    build_compute_metrics,
    build_training_arguments,
    ensure_tensorboard_available,
    load_label_space,
    load_model_and_tokenizer,
    load_split_samples,
    resolve_device,
    tokenize_dataset,
)


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Train a bert-base-chinese baseline for intent classification.")
    parser.add_argument("--model-name-or-path", default="bert-base-chinese", help="HF model id or local model path.")
    parser.add_argument(
        "--train-file",
        type=Path,
        default=project_root / "data" / "processed" / "train.jsonl",
        help="Training jsonl file.",
    )
    parser.add_argument(
        "--validation-file",
        type=Path,
        default=project_root / "data" / "processed" / "validation.jsonl",
        help="Validation jsonl file.",
    )
    parser.add_argument(
        "--label-space-file",
        type=Path,
        default=project_root / "data" / "processed" / "label_space.json",
        help="Label space json file.",
    )
    parser.add_argument("--output-dir", type=Path, default=project_root / "outputs" / "bert_baseline", help="Training output directory.")
    parser.add_argument(
        "--logging-dir",
        type=Path,
        default=Path("/root/tf-logs"),
        help="TensorBoard logging directory.",
    )
    parser.add_argument("--max-length", type=int, default=128, help="Tokenizer max length.")
    parser.add_argument("--learning-rate", type=float, default=2e-5, help="Training learning rate.")
    parser.add_argument("--num-train-epochs", type=float, default=5.0, help="Training epochs.")
    parser.add_argument("--per-device-train-batch-size", type=int, default=32, help="Train batch size.")
    parser.add_argument("--per-device-eval-batch-size", type=int, default=64, help="Eval batch size.")
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=1,
        help="Gradient accumulation steps.",
    )
    parser.add_argument("--weight-decay", type=float, default=0.01, help="Weight decay.")
    parser.add_argument("--warmup-ratio", type=float, default=0.1, help="Warmup ratio.")
    parser.add_argument("--eval-steps", type=int, default=100, help="Evaluation interval in steps.")
    parser.add_argument("--save-steps", type=int, default=100, help="Checkpoint save interval in steps.")
    parser.add_argument("--logging-steps", type=int, default=20, help="Logging interval in steps.")
    parser.add_argument("--save-total-limit", type=int, default=2, help="Maximum number of checkpoints to keep.")
    parser.add_argument("--dataloader-num-workers", type=int, default=4, help="Dataloader worker count.")
    parser.add_argument("--max-grad-norm", type=float, default=1.0, help="Gradient clipping value.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="Execution device.")
    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=None,
        help="Optional cap for train samples, useful for dry run.",
    )
    parser.add_argument("--max-eval-samples", type=int, default=None, help="Optional cap for validation samples, useful for dry run.")
    return parser.parse_args()
def main() -> None:
    from transformers import DataCollatorWithPadding, Trainer

    args = parse_args()
    ensure_tensorboard_available()

    label_space = load_label_space(args.label_space_file)
    label2id = {label: index for index, label in enumerate(label_space)}
    id2label = {index: label for label, index in label2id.items()}

    train_samples, train_dataset = load_split_samples(
        args.train_file,
        "train",
        label2id,
        args.max_train_samples,
    )
    validation_samples, validation_dataset = load_split_samples(
        args.validation_file,
        "validation",
        label2id,
        args.max_eval_samples,
    )
    if not train_samples or not validation_samples:
        raise ValueError("train/validation splits must both be non-empty")

    device = resolve_device(args.device)
    model, tokenizer = load_model_and_tokenizer(args.model_name_or_path, num_labels=len(label_space), id2label=id2label)
    train_dataset = tokenize_dataset(train_dataset, tokenizer, args.max_length)
    validation_dataset = tokenize_dataset(validation_dataset, tokenizer, args.max_length)

    training_args = build_training_arguments(
        output_dir=args.output_dir,
        logging_dir=args.logging_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        num_train_epochs=args.num_train_epochs,
        warmup_ratio=args.warmup_ratio,
        max_grad_norm=args.max_grad_norm,
        save_total_limit=args.save_total_limit,
        seed=args.seed,
        dataloader_num_workers=args.dataloader_num_workers,
        eval_steps=args.eval_steps,
        save_steps=args.save_steps,
        logging_steps=args.logging_steps,
        device=device,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=build_compute_metrics(label_space),
    )

    trainer.train()
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))

    best_checkpoint = trainer.state.best_model_checkpoint
    best_output_dir = args.output_dir.parent / f"{args.output_dir.name}_best"
    if best_checkpoint is None:
        raise RuntimeError("Trainer did not record best_model_checkpoint")

    best_checkpoint_path = Path(best_checkpoint)
    best_info = {
        "best_model_checkpoint": str(best_checkpoint_path),
        "best_output_dir": str(best_output_dir),
        "output_dir": str(args.output_dir),
        "logging_dir": str(args.logging_dir),
        "num_train_samples": len(train_samples),
        "num_validation_samples": len(validation_samples),
        "best_metric": trainer.state.best_metric,
    }
    with (args.output_dir / "best_model_info.json").open("w", encoding="utf-8") as f:
        json.dump(best_info, f, ensure_ascii=False, indent=2)

    if best_output_dir.exists():
        shutil.rmtree(best_output_dir)
    shutil.copytree(best_checkpoint_path, best_output_dir)

    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "best_output_dir": str(best_output_dir),
                "logging_dir": str(args.logging_dir),
                "num_train_samples": len(train_samples),
                "num_validation_samples": len(validation_samples),
                "best_model_checkpoint": best_checkpoint,
                "best_metric": trainer.state.best_metric,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
