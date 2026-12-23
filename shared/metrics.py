"""Shared CER, WER and KHCWER scoring for all models.

The scoring logic matches the team's previous ``find_cer_wer.py`` copies and
the pinned KHCWER implementation (commit 17e44f03ad14ec34ecb5dc5c0d2abc596dd45ed3).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, Sequence

try:
    from .khmer_norm import clean_and_normalize
except ImportError:
    from khmer_norm import clean_and_normalize

OUTPUT_FIELDS = ("image_id", "gt", "prediction", "cer", "wer")
_ID_FIELDS = ("image_id", "id", "name", "line_id", "image")
_PREDICTION_FIELDS = ("prediction", "ocr", "predicted_text")
_GROUND_TRUTH_FIELDS = ("gt", "ground_truth", "text")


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
    import khmercut

    gt_clean = clean_and_normalize(gt)
    prediction_clean = clean_and_normalize(prediction)
    gt_words = khmercut.tokenize(gt_clean)
    prediction_words = khmercut.tokenize(prediction_clean)
    return (
        calculate_cer(gt_clean, prediction_clean),
        calculate_wer(gt_words, prediction_words),
    )


def score_prediction(image_id: str, gt: str, prediction: str) -> dict[str, Any]:
    cer, wer = calculate_text_metrics(gt, prediction)
    return {
        "image_id": image_id,
        "gt": gt,
        "prediction": prediction,
        "cer": cer,
        "wer": wer,
    }


def _first_value(record: Mapping[str, Any], keys: Iterable[str]) -> Any:
    for key in keys:
        value = record.get(key)
        if value not in (None, ""):
            return value
    return None


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "".join(parts)
    return ""


def _messages_ground_truth(messages: Any) -> str | None:
    if not isinstance(messages, list):
        return None
    for message in messages:
        if isinstance(message, dict) and message.get("role") == "assistant":
            return _content_text(message.get("content", ""))
    return None


def _image_keys(value: Any) -> list[str]:
    text = str(value).replace("\\", "/")
    path = PurePosixPath(text)
    return list(dict.fromkeys(key for key in (text, path.name, path.stem) if key))


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as input_file:
        reader = csv.DictReader(input_file)
        if not reader.fieldnames or "gt" not in reader.fieldnames:
            raise ValueError(f"{path} must contain a 'gt' column")
        if "prediction" in reader.fieldnames:
            prediction_column = "prediction"
        elif "ocr" in reader.fieldnames:
            prediction_column = "ocr"
        else:
            raise ValueError(f"{path} must contain a 'prediction' or 'ocr' column")
        return [
            {
                "image_id": row.get("image_id") or row.get("id") or row.get("name", ""),
                "gt": row.get("gt", ""),
                "prediction": row.get(prediction_column, ""),
            }
            for row in reader
        ]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open(encoding="utf-8-sig") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from error
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            records.append(record)
    return records


def load_predictions(path: Path) -> dict[str, tuple[str, str]]:
    """Map image ids (path, filename and stem) to (original id, prediction)."""

    if path.suffix.lower() == ".jsonl":
        records = _read_jsonl(path)
    else:
        with path.open(encoding="utf-8-sig", newline="") as input_file:
            records = list(csv.DictReader(input_file))

    predictions: dict[str, tuple[str, str]] = {}
    for index, record in enumerate(records, start=1):
        prediction = _first_value(record, _PREDICTION_FIELDS)
        if prediction is None:
            raise ValueError(
                f"{path}: record {index} has no 'prediction', 'ocr' or 'predicted_text' field"
            )
        image_id = _first_value(record, _ID_FIELDS)
        if image_id is None:
            raise ValueError(f"{path}: record {index} has no image identifier")
        for key in _image_keys(image_id):
            predictions[key] = (str(image_id), str(prediction))
    return predictions


def _lookup_prediction(
    predictions: Mapping[str, tuple[str, str]], values: Iterable[Any]
) -> tuple[str, str] | None:
    for value in values:
        if value in (None, ""):
            continue
        for key in _image_keys(value):
            match = predictions.get(key)
            if match is not None:
                return match
    return None


def _jsonl_row(
    record: dict[str, Any],
    index: int,
    predictions: Mapping[str, tuple[str, str]] | None,
) -> dict[str, str]:
    images = record.get("images")
    image_value = images[0] if isinstance(images, list) and images else images
    explicit_id = _first_value(record, _ID_FIELDS)
    image_id = str(explicit_id if explicit_id is not None else image_value or "")

    gt = _first_value(record, _GROUND_TRUTH_FIELDS)
    if gt is None:
        gt = _messages_ground_truth(record.get("messages"))
    if gt is None:
        raise ValueError(f"JSONL record {index} has no ground-truth text")

    prediction = _first_value(record, _PREDICTION_FIELDS)
    if prediction is None and predictions is not None:
        match = _lookup_prediction(
            predictions,
            (
                explicit_id,
                image_value,
                record.get("image_id"),
                record.get("id"),
                record.get("name"),
            ),
        )
        if match is not None:
            matched_id, prediction = match
            if explicit_id is None:
                image_id = matched_id
    if prediction is None:
        raise ValueError(
            f"JSONL record {index} has no prediction; add a 'prediction'/'ocr' field "
            "or pass --predictions"
        )
    return {"image_id": image_id, "gt": str(gt), "prediction": str(prediction)}


def read_evaluation_rows(
    path: Path, predictions_path: Path | None = None
) -> list[dict[str, str]]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        predictions = load_predictions(predictions_path) if predictions_path else None
        return [
            _jsonl_row(record, index, predictions)
            for index, record in enumerate(_read_jsonl(path), start=1)
        ]
    if suffix == ".csv":
        if predictions_path is not None:
            raise ValueError("--predictions is only used with JSONL inputs")
        return _read_csv_rows(path)
    raise ValueError(f"Unsupported input format for {path}; expected .csv or .jsonl")


def evaluate_file(
    input_path: Path, predictions_path: Path | None = None
) -> list[dict[str, Any]]:
    rows = read_evaluation_rows(input_path, predictions_path)
    return [score_prediction(row["image_id"], row["gt"], row["prediction"]) for row in rows]


def write_evaluation_rows(rows: Iterable[Mapping[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=list(OUTPUT_FIELDS))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Input CSV or JSONL with ground truth and predictions")
    parser.add_argument(
        "--predictions",
        type=Path,
        help="Optional predictions CSV/JSONL keyed by image id (for JSONL inputs)",
    )
    parser.add_argument("--output", type=Path, default=Path("output_wer_cer.csv"))
    args = parser.parse_args()

    rows = evaluate_file(args.input, args.predictions)
    write_evaluation_rows(rows, args.output)
    print(f"Saved metrics for {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
