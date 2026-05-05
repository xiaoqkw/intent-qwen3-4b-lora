import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional


SYSTEM_PROMPT = (
    "你是中文语音助手的意图识别模型。"
    "请根据用户输入判断唯一最合适的意图类别。"
    "只输出 JSON，格式为 {\"intent\": \"...\"}，不要输出额外解释。"
)

USER_PROMPT_TEMPLATE = "请识别这句话的意图类别：\n{text}"

DEFAULT_SPLIT_FILES = {
    "train": "train.jsonl",
    "validation": "validation.jsonl",
    "test": "test.jsonl",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and convert amazon_massive_intent_zh-CN to LLaMA-Factory OpenAI format."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "processed",
        help="Directory to save processed jsonl files.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "raw",
        help="Directory to save raw downloaded dataset cache.",
    )
    parser.add_argument(
        "--max-samples-per-split",
        type=int,
        default=None,
        help="Optional cap for each split, useful for local debugging.",
    )
    parser.add_argument(
        "--label-field",
        choices=["label_text", "label_text_ch"],
        default="label_text",
        help="Which label field to use as training target when source=huggingface.",
    )
    return parser.parse_args()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def build_record(text: str, intent: str) -> Dict[str, List[Dict[str, str]]]:
    text = text.strip()
    intent = intent.strip()
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_PROMPT_TEMPLATE.format(text=text)},
            {"role": "assistant", "content": json.dumps({"intent": intent}, ensure_ascii=False)},
        ]
    }


def write_jsonl(records: Iterable[Dict], output_path: Path) -> int:
    count = 0
    with output_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def maybe_limit(records: List[Dict], max_samples: Optional[int]) -> List[Dict]:
    if max_samples is None:
        return records
    return records[:max_samples]


def convert_huggingface_dataset(
    raw_dir: Path,
    output_dir: Path,
    label_field: str,
    max_samples_per_split: Optional[int],
) -> Dict[str, int]:
    from datasets import load_dataset

    dataset = load_dataset(
        "SetFit/amazon_massive_intent_zh-CN",
        cache_dir=str(raw_dir),
    )

    counts = {}
    for split_name, output_name in DEFAULT_SPLIT_FILES.items():
        split = dataset[split_name]
        records = [build_record(item["text"], item[label_field]) for item in split]
        records = maybe_limit(records, max_samples_per_split)
        counts[split_name] = write_jsonl(records, output_dir / output_name)
    return counts


def write_label_space(output_dir: Path, label_space: List[str]) -> None:
    metadata = {
        "task": "intent_classification",
        "output_format": {"intent": "string"},
        "label_space": sorted(set(label_space)),
    }
    with (output_dir / "label_space.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)


def collect_labels_from_jsonl(jsonl_path: Path) -> List[str]:
    labels = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            assistant = record["messages"][-1]["content"]
            labels.append(json.loads(assistant)["intent"])
    return labels


def main() -> None:
    args = parse_args()
    ensure_dir(args.raw_dir)
    ensure_dir(args.output_dir)

    counts = convert_huggingface_dataset(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        label_field=args.label_field,
        max_samples_per_split=args.max_samples_per_split,
    )

    label_space = []
    for split_file in DEFAULT_SPLIT_FILES.values():
        file_path = args.output_dir / split_file
        if file_path.exists():
            label_space.extend(collect_labels_from_jsonl(file_path))
    write_label_space(args.output_dir, label_space)

    summary_path = args.output_dir / "prepare_summary.json"
    summary_payload = {
        "source": "huggingface",
        "label_field": args.label_field,
        "counts": counts,
    }
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary_payload, f, ensure_ascii=False, indent=2)

    print(json.dumps({"output_dir": str(args.output_dir), "counts": counts}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
