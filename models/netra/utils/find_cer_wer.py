"""CER and WER helpers, plus a small CSV evaluation command."""

import argparse
import csv
from pathlib import Path
from typing import Sequence

import khmercut

try:
    from .khmer_norm import clean_and_normalize
except ImportError:
    from khmer_norm import clean_and_normalize


def _sequence_distance(left: Sequence[str], right: Sequence[str]) -> int:
    previous = list(range(len(right) + 1))
    for row, left_item in enumerate(left, start=1):
        current = [row]
        for column, right_item in enumerate(right, start=1):
            current.append(
                min(
                    current[column - 1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (left_item != right_item),
                )
            )
        previous = current
    return previous[-1]


def calculate_wer(gt_words: Sequence[str], ocr_words: Sequence[str]) -> float:
    gt_words = [clean_and_normalize(word) for word in gt_words]
    ocr_words = [clean_and_normalize(word) for word in ocr_words]
    if gt_words == ocr_words:
        return 0.0
    return _sequence_distance(gt_words, ocr_words) / max(
        len(gt_words), len(ocr_words)
    )


def calculate_cer(gt_text: str, ocr_text: str) -> float:
    gt_text = clean_and_normalize(gt_text)
    ocr_text = clean_and_normalize(ocr_text)
    if gt_text == ocr_text:
        return 0.0
    return _sequence_distance(gt_text, ocr_text) / max(len(gt_text), len(ocr_text))


def calculate_text_metrics(gt: str, prediction: str) -> tuple[float, float]:
    gt_clean = clean_and_normalize(gt)
    prediction_clean = clean_and_normalize(prediction)
    gt_words = khmercut.tokenize(gt_clean)
    prediction_words = khmercut.tokenize(prediction_clean)
    return (
        calculate_cer(gt_clean, prediction_clean),
        calculate_wer(gt_words, prediction_words),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Input CSV with gt and prediction/ocr")
    parser.add_argument("--output", type=Path, default=Path("output_wer_cer.csv"))
    args = parser.parse_args()

    with args.input.open(encoding="utf-8-sig", newline="") as input_file:
        reader = csv.DictReader(input_file)
        if not reader.fieldnames or "gt" not in reader.fieldnames:
            raise ValueError(f"{args.input} must contain a 'gt' column")
        prediction_column = (
            "prediction" if "prediction" in reader.fieldnames else "ocr"
        )
        if prediction_column not in reader.fieldnames:
            raise ValueError(
                f"{args.input} must contain a 'prediction' or 'ocr' column"
            )

        rows = []
        for row in reader:
            cer, wer = calculate_text_metrics(
                row.get("gt", ""), row.get(prediction_column, "")
            )
            rows.append(
                {
                    "image_id": row.get("image_id") or row.get("id") or row.get("name", ""),
                    "gt": row.get("gt", ""),
                    "prediction": row.get(prediction_column, ""),
                    "cer": cer,
                    "wer": wer,
                }
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=["image_id", "gt", "prediction", "cer", "wer"],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved metrics for {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
