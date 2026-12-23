"""Shared CER, WER and KHCWER scoring for all models.

The scoring logic matches the team's previous ``find_cer_wer.py`` copies and
the pinned KHCWER implementation (commit 17e44f03ad14ec34ecb5dc5c0d2abc596dd45ed3).
"""

# Standard-library imports.
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, Sequence

# Support both package and direct-module imports.
try:
    from .khmer_norm import clean_and_normalize
except ImportError:
    from khmer_norm import clean_and_normalize

# Output schema and accepted input field aliases.
OUTPUT_FIELDS = ("image_id", "gt", "prediction", "cer", "wer")
_ID_FIELDS = ("image_id", "id", "name", "line_id", "image")
_PREDICTION_FIELDS = ("prediction", "ocr", "predicted_text")
_GROUND_TRUTH_FIELDS = ("gt", "ground_truth", "text")


# Compute Levenshtein distance between two token sequences.
def _sequence_distance(left: Sequence[str], right: Sequence[str]) -> int:
    previous = list(range(len(right) + 1))
    # Fill the edit-distance matrix row by row.
    for row, left_item in enumerate(left, start=1):
        current = [row]
        for column, right_item in enumerate(right, start=1):
            # Choose the cheapest insert, delete or substitute cost.
            current.append(
                min(
                    current[column - 1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (left_item != right_item),
                )
            )
        previous = current
    return previous[-1]


# Compute word error rate over normalized word sequences.
def calculate_wer(gt_words: Sequence[str], ocr_words: Sequence[str]) -> float:
    # Normalize words and short-circuit identical sequences.
    gt_words = [clean_and_normalize(word) for word in gt_words]
    ocr_words = [clean_and_normalize(word) for word in ocr_words]
    if gt_words == ocr_words:
        return 0.0
    return _sequence_distance(gt_words, ocr_words) / max(
        len(gt_words), len(ocr_words)
    )


# Compute character error rate over normalized text.
def calculate_cer(gt_text: str, ocr_text: str) -> float:
    # Normalize text and short-circuit identical strings.
    gt_text = clean_and_normalize(gt_text)
    ocr_text = clean_and_normalize(ocr_text)
    if gt_text == ocr_text:
        return 0.0
    return _sequence_distance(gt_text, ocr_text) / max(len(gt_text), len(ocr_text))


# Compute CER and khmercut-tokenized WER together.
def calculate_text_metrics(gt: str, prediction: str) -> tuple[float, float]:
    import khmercut

    gt_clean = clean_and_normalize(gt)
    prediction_clean = clean_and_normalize(prediction)
    # Tokenize normalized text into Khmer words.
    gt_words = khmercut.tokenize(gt_clean)
    prediction_words = khmercut.tokenize(prediction_clean)
    return (
        calculate_cer(gt_clean, prediction_clean),
        calculate_wer(gt_words, prediction_words),
    )


# Score one ground-truth and prediction pair.
def score_prediction(image_id: str, gt: str, prediction: str) -> dict[str, Any]:
    cer, wer = calculate_text_metrics(gt, prediction)
    return {
        "image_id": image_id,
        "gt": gt,
        "prediction": prediction,
        "cer": cer,
        "wer": wer,
    }


# Return the first non-empty value among alias keys.
def _first_value(record: Mapping[str, Any], keys: Iterable[str]) -> Any:
    # Scan alias keys in priority order.
    for key in keys:
        value = record.get(key)
        if value not in (None, ""):
            return value
    return None


# Extract text from a string or structured content list.
def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        # Collect text parts from structured content.
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "".join(parts)
    return ""


# Extract ground truth from assistant chat messages.
def _messages_ground_truth(messages: Any) -> str | None:
    if not isinstance(messages, list):
        return None
    # Return content from the first assistant message.
    for message in messages:
        if isinstance(message, dict) and message.get("role") == "assistant":
            return _content_text(message.get("content", ""))
    return None


# Return lookup keys for an image path.
def _image_keys(value: Any) -> list[str]:
    text = str(value).replace("\\", "/")
    path = PurePosixPath(text)
    return list(dict.fromkeys(key for key in (text, path.name, path.stem) if key))


# Read CSV evaluation rows with required columns.
def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as input_file:
        reader = csv.DictReader(input_file)
        # Validate required gt and prediction columns.
        if not reader.fieldnames or "gt" not in reader.fieldnames:
            raise ValueError(f"{path} must contain a 'gt' column")
        if "prediction" in reader.fieldnames:
            prediction_column = "prediction"
        elif "ocr" in reader.fieldnames:
            prediction_column = "ocr"
        else:
            raise ValueError(f"{path} must contain a 'prediction' or 'ocr' column")
        # Normalize each row into evaluation fields.
        return [
            {
                "image_id": row.get("image_id") or row.get("id") or row.get("name", ""),
                "gt": row.get("gt", ""),
                "prediction": row.get(prediction_column, ""),
            }
            for row in reader
        ]


# Read and validate JSONL records.
def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open(encoding="utf-8-sig") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            # Skip blank lines.
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from error
            # Require each record to be a JSON object.
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            records.append(record)
    return records


# Map image ids to (original id, prediction) from a predictions file.
def load_predictions(path: Path) -> dict[str, tuple[str, str]]:
    """Map image ids (path, filename and stem) to (original id, prediction)."""

    # Load records from JSONL or CSV by extension.
    if path.suffix.lower() == ".jsonl":
        records = _read_jsonl(path)
    else:
        with path.open(encoding="utf-8-sig", newline="") as input_file:
            records = list(csv.DictReader(input_file))

    predictions: dict[str, tuple[str, str]] = {}
    # Index predictions by full path, filename and stem.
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


# Find a prediction matching any candidate image identifier.
def _lookup_prediction(
    predictions: Mapping[str, tuple[str, str]], values: Iterable[Any]
) -> tuple[str, str] | None:
    # Try each candidate identifier and its lookup keys.
    for value in values:
        if value in (None, ""):
            continue
        for key in _image_keys(value):
            match = predictions.get(key)
            if match is not None:
                return match
    return None


# Convert one JSONL record into an evaluation row.
def _jsonl_row(
    record: dict[str, Any],
    index: int,
    predictions: Mapping[str, tuple[str, str]] | None,
) -> dict[str, str]:
    images = record.get("images")
    image_value = images[0] if isinstance(images, list) and images else images
    explicit_id = _first_value(record, _ID_FIELDS)
    image_id = str(explicit_id if explicit_id is not None else image_value or "")

    # Prefer explicit ground truth over assistant messages.
    gt = _first_value(record, _GROUND_TRUTH_FIELDS)
    if gt is None:
        gt = _messages_ground_truth(record.get("messages"))
    if gt is None:
        raise ValueError(f"JSONL record {index} has no ground-truth text")

    # Fall back to the predictions index when inline prediction is absent.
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


# Read evaluation rows from CSV or JSONL.
def read_evaluation_rows(
    path: Path, predictions_path: Path | None = None
) -> list[dict[str, str]]:
    suffix = path.suffix.lower()
    # JSONL may merge predictions from a separate file.
    if suffix == ".jsonl":
        predictions = load_predictions(predictions_path) if predictions_path else None
        return [
            _jsonl_row(record, index, predictions)
            for index, record in enumerate(_read_jsonl(path), start=1)
        ]
    # CSV must carry predictions inline.
    if suffix == ".csv":
        if predictions_path is not None:
            raise ValueError("--predictions is only used with JSONL inputs")
        return _read_csv_rows(path)
    # Reject unsupported input formats.
    raise ValueError(f"Unsupported input format for {path}; expected .csv or .jsonl")


# Score every row from an input file.
def evaluate_file(
    input_path: Path, predictions_path: Path | None = None
) -> list[dict[str, Any]]:
    rows = read_evaluation_rows(input_path, predictions_path)
    return [score_prediction(row["image_id"], row["gt"], row["prediction"]) for row in rows]


# Write scored rows to a CSV file.
def write_evaluation_rows(rows: Iterable[Mapping[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=list(OUTPUT_FIELDS))
        writer.writeheader()
        writer.writerows(rows)


# Parse CLI arguments, evaluate input and write results.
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


# Allow running metrics evaluation as a module.
if __name__ == "__main__":
    main()
