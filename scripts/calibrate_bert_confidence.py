from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import optim


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Calibrate BERT top-label confidence with temperature scaling.")
    parser.add_argument("--validation-metadata", type=Path, required=True)
    parser.add_argument("--validation-logits", type=Path, required=True)
    parser.add_argument("--label-space-file", type=Path, default=project_root / "data" / "processed" / "label_space.json")
    parser.add_argument("--output-dir", type=Path, default=project_root / "eval" / "bert_calibration")
    parser.add_argument("--num-bins", type=int, default=15)
    return parser.parse_args()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_metadata(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def load_label_space(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)["label_space"]


def validate_logits_matrix(logits: np.ndarray, metadata: list[dict], label_space: list[str], source_name: str) -> None:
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


def top_label_probs_from_logits(logits: np.ndarray, temperature: float) -> tuple[np.ndarray, np.ndarray]:
    scaled_logits = torch.tensor(logits / temperature, dtype=torch.float32)
    probabilities = torch.softmax(scaled_logits, dim=-1).numpy()
    predicted_ids = probabilities.argmax(axis=-1)
    confidences = probabilities.max(axis=-1)
    return predicted_ids, confidences


def compute_top_label_ece(correctness: np.ndarray, confidences: np.ndarray, num_bins: int) -> tuple[float, list[dict]]:
    bin_edges = np.linspace(0.0, 1.0, num_bins + 1)
    rows = []
    ece = 0.0
    total = len(confidences)
    for idx in range(num_bins):
        left, right = bin_edges[idx], bin_edges[idx + 1]
        if idx == num_bins - 1:
            mask = (confidences >= left) & (confidences <= right)
        else:
            mask = (confidences >= left) & (confidences < right)
        count = int(mask.sum())
        if count == 0:
            rows.append(
                {
                    "bin_index": idx,
                    "bin_left": float(left),
                    "bin_right": float(right),
                    "count": 0,
                    "avg_confidence": None,
                    "accuracy": None,
                    "gap": None,
                }
            )
            continue
        avg_confidence = float(confidences[mask].mean())
        accuracy = float(correctness[mask].mean())
        gap = abs(avg_confidence - accuracy)
        ece += gap * (count / total)
        rows.append(
            {
                "bin_index": idx,
                "bin_left": float(left),
                "bin_right": float(right),
                "count": count,
                "avg_confidence": avg_confidence,
                "accuracy": accuracy,
                "gap": gap,
            }
        )
    return float(ece), rows


def compute_top_label_brier(correctness: np.ndarray, confidences: np.ndarray) -> float:
    return float(np.mean((confidences - correctness) ** 2))


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    logits_tensor = torch.tensor(logits, dtype=torch.float32)
    labels_tensor = torch.tensor(labels, dtype=torch.long)
    temperature = torch.nn.Parameter(torch.ones(1, dtype=torch.float32))
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = optim.LBFGS([temperature], lr=0.1, max_iter=100)

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = criterion(logits_tensor / temperature.clamp_min(1e-3), labels_tensor)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(temperature.detach().clamp_min(1e-3).item())


def save_reliability_plot(before_rows: list[dict], after_rows: list[dict], output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, rows, title in zip(
        axes,
        [before_rows, after_rows],
        ["Before Temperature Scaling", "After Temperature Scaling"],
    ):
        xs = [row["avg_confidence"] if row["avg_confidence"] is not None else 0.0 for row in rows]
        ys = [row["accuracy"] if row["accuracy"] is not None else 0.0 for row in rows]
        widths = [row["bin_right"] - row["bin_left"] for row in rows]
        lefts = [row["bin_left"] for row in rows]
        ax.bar(lefts, ys, width=widths, align="edge", alpha=0.7, color="#4C78A8", edgecolor="white")
        ax.plot([0, 1], [0, 1], linestyle="--", color="#E45756", linewidth=1)
        ax.scatter(xs, ys, color="#222222", s=15)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Confidence")
        ax.set_title(title)
    axes[0].set_ylabel("Accuracy")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    ensure_dir(args.output_dir)

    metadata = load_metadata(args.validation_metadata)
    logits = np.load(args.validation_logits)
    label_space = load_label_space(args.label_space_file)
    validate_logits_matrix(logits, metadata, label_space, "validation")
    label2id = {label: idx for idx, label in enumerate(label_space)}
    labels = np.asarray([label2id[row["gold_intent"]] for row in metadata], dtype=np.int64)

    predicted_ids_before, confidences_before = top_label_probs_from_logits(logits, temperature=1.0)
    correctness_before = (predicted_ids_before == labels).astype(np.float32)
    ece_before, before_rows = compute_top_label_ece(correctness_before, confidences_before, args.num_bins)
    brier_before = compute_top_label_brier(correctness_before, confidences_before)

    temperature = fit_temperature(logits, labels)
    predicted_ids_after, confidences_after = top_label_probs_from_logits(logits, temperature=temperature)
    correctness_after = (predicted_ids_after == labels).astype(np.float32)
    ece_after, after_rows = compute_top_label_ece(correctness_after, confidences_after, args.num_bins)
    brier_after = compute_top_label_brier(correctness_after, confidences_after)

    reliability_df = pd.DataFrame(
        [{"phase": "before", **row} for row in before_rows] + [{"phase": "after", **row} for row in after_rows]
    )
    reliability_df.to_csv(args.output_dir / "reliability_before_after.csv", index=False, encoding="utf-8-sig")
    save_reliability_plot(before_rows, after_rows, args.output_dir / "reliability_diagram_before_after.png")

    temperature_payload = {
        "temperature": temperature,
        "num_validation_samples": len(metadata),
        "calibration_type": "top_label_confidence",
        "ece_before": ece_before,
        "ece_after": ece_after,
        "brier_before": brier_before,
        "brier_after": brier_after,
    }
    with (args.output_dir / "temperature.json").open("w", encoding="utf-8") as f:
        json.dump(temperature_payload, f, ensure_ascii=False, indent=2)
    with (args.output_dir / "calibration_summary.json").open("w", encoding="utf-8") as f:
        json.dump(temperature_payload, f, ensure_ascii=False, indent=2)

    print(json.dumps({"output_dir": str(args.output_dir), **temperature_payload}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
