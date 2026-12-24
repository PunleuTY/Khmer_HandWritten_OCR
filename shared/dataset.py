"""Dataset root resolution, split loading and layout validation.

The dataset is never committed (``data/`` is gitignored). Nothing here reads
the dataset at import time; missing files raise only when a loader or
validator is called.
"""

# Standard-library imports.
from __future__ import annotations

import csv
import hashlib
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

# Dataset layout constants and default locations.
DATASET_ENV_VAR = "KHMER_OCR_DATASET_DIR"
SPLITS = ("train", "val", "test")
EXPECTED_COUNTS = {"train": 12614, "val": 194, "test": 217}
CSV_COLUMNS = ("image", "text", "source")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "khmer_handwritten_ocr_dataset"
FORMATS = ("csv", "jsonl")


# Reject splits outside the supported set.
def _validate_split(split: str) -> None:
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}; choose from {', '.join(SPLITS)}")


# Reject unsupported file formats.
def _validate_format(format: str) -> None:
    if format not in FORMATS:
        raise ValueError(f"Unknown format {format!r}; choose from {', '.join(FORMATS)}")


# Resolve root from explicit path, env var or default.
def resolve_dataset_root(explicit: str | os.PathLike[str] | None = None) -> Path:
    """Resolve the dataset root: explicit path > env var > repo data/ default."""

    # Explicit path takes precedence.
    if explicit is not None:
        return Path(explicit).expanduser().resolve()
    # Fall back to the environment variable.
    env_value = os.environ.get(DATASET_ENV_VAR)
    if env_value:
        return Path(env_value).expanduser().resolve()
    # Fall back to the repository default location.
    return DEFAULT_DATASET_PATH.resolve()


# Build the path map for one split.
def split_paths(split: str, root: str | os.PathLike[str] | None = None) -> dict[str, Path]:
    """Return the CSV, JSONL and images paths for one split."""

    _validate_split(split)
    base = resolve_dataset_root(root)
    return {
        "csv": base / f"{split}.csv",
        "jsonl": base / f"{split}.jsonl",
        "images": base / "images" / split,
    }


# Build a consistent missing-file error.
def _missing_file(path: Path) -> FileNotFoundError:
    return FileNotFoundError(
        f"Dataset file not found: {path}. Place the dataset at {DEFAULT_DATASET_PATH} "
        f"or set {DATASET_ENV_VAR} to the dataset root."
    )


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


# Extract the first assistant text from chat messages.
def _assistant_text(messages: Any) -> str | None:
    if not isinstance(messages, list):
        return None
    # Find and return the first assistant message content.
    for message in messages:
        if isinstance(message, dict) and message.get("role") == "assistant":
            return _content_text(message.get("content", ""))
    return None


# Read and validate rows from a CSV split file.
def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as input_file:
        reader = csv.DictReader(input_file)
        fieldnames = reader.fieldnames or []
        missing = [column for column in CSV_COLUMNS if column not in fieldnames]
        # Ensure all required CSV columns exist.
        if missing:
            raise ValueError(
                f"{path} is missing columns: {', '.join(missing)} "
                f"(expected {', '.join(CSV_COLUMNS)})"
            )
        # Normalize each row to image, text and source fields.
        return [
            {
                "image": row.get("image") or "",
                "text": row.get("text") or "",
                "source": row.get("source") or "",
            }
            for row in reader
        ]


# Read and validate JSONL split records.
def _load_jsonl(path: Path) -> list[dict[str, str]]:
    rows = []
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
            images = record.get("images")
            if not isinstance(images, list) or not images:
                raise ValueError(f"{path}:{line_number}: missing 'images' entry")
            # Require an assistant transcription.
            text = _assistant_text(record.get("messages"))
            if text is None:
                raise ValueError(f"{path}:{line_number}: missing assistant transcription")
            rows.append(
                {
                    "image": str(images[0]),
                    "text": text,
                    "source": str(record.get("source") or ""),
                }
            )
    return rows


# Load one split in the requested format.
def load_split(
    split: str,
    root: str | os.PathLike[str] | None = None,
    format: str = "csv",
) -> list[dict[str, str]]:
    """Load one split as CSV or JSONL records with image/text/source keys."""

    _validate_split(split)
    _validate_format(format)
    path = split_paths(split, root)[format]
    if not path.is_file():
        raise _missing_file(path)
    # Route to the matching file parser.
    if format == "csv":
        return _load_csv(path)
    return _load_jsonl(path)


# Resolve a dataset image path relative to the dataset root.
def resolve_image(
    image_or_row: str | Mapping[str, Any],
    split: str | None = None,
    root: str | os.PathLike[str] | None = None,
) -> Path:
    """Resolve a dataset image path (or a split record) relative to the root."""

    # Validate the optional split name.
    if split is not None:
        _validate_split(split)
    image = image_or_row.get("image") if isinstance(image_or_row, Mapping) else image_or_row
    if not isinstance(image, (str, os.PathLike)) or not str(image):
        raise ValueError("Record must contain a non-empty 'image' path")
    path = Path(str(image))
    # Return absolute paths unchanged.
    if path.is_absolute():
        return path
    return resolve_dataset_root(root) / path


# Validate required files, counts and images for all splits.
def validate_layout(
    root: str | os.PathLike[str] | None = None,
    *,
    expected_counts: Mapping[str, int] | None = EXPECTED_COUNTS,
    check_images: bool = True,
) -> dict[str, int]:
    """Validate required files, split counts and (optionally) image files."""

    base = resolve_dataset_root(root)
    # Ensure the dataset root directory exists.
    if not base.is_dir():
        raise FileNotFoundError(
            f"Dataset root not found: {base}. Place the dataset at "
            f"{DEFAULT_DATASET_PATH} or set {DATASET_ENV_VAR} to the dataset root."
        )

    counts: dict[str, int] = {}
    # Validate every split in the dataset layout.
    for split in SPLITS:
        paths = split_paths(split, base)
        # Check that required split files and image folder exist.
        if not paths["csv"].is_file():
            raise _missing_file(paths["csv"])
        if not paths["jsonl"].is_file():
            raise _missing_file(paths["jsonl"])
        if not paths["images"].is_dir():
            raise FileNotFoundError(f"Dataset images folder not found: {paths['images']}")

        csv_rows = _load_csv(paths["csv"])
        jsonl_rows = _load_jsonl(paths["jsonl"])
        # Compare CSV and JSONL row counts.
        if len(csv_rows) != len(jsonl_rows):
            raise ValueError(
                f"Split '{split}' count mismatch: {len(csv_rows)} CSV rows vs "
                f"{len(jsonl_rows)} JSONL records"
            )
        expected = expected_counts.get(split) if expected_counts is not None else None
        if expected is not None and len(csv_rows) != expected:
            raise ValueError(
                f"Split '{split}' has {len(csv_rows)} rows; expected {expected}"
            )
        # Compare CSV and JSONL image references.
        if {row["image"] for row in csv_rows} != {row["image"] for row in jsonl_rows}:
            raise ValueError(f"Split '{split}' CSV and JSONL image sets differ")

        # Optionally confirm that every referenced image file exists.
        if check_images:
            images = {row["image"] for row in csv_rows}
            missing = sorted(image for image in images if not (base / image).is_file())
            if missing:
                raise FileNotFoundError(
                    f"Split '{split}' has {len(missing)} missing image(s), "
                    f"e.g. {', '.join(missing[:3])}"
                )
        counts[split] = len(csv_rows)
    return counts


# Compute a deterministic hash of a split's CSV content.
def fingerprint(
    split: str,
    root: str | os.PathLike[str] | None = None,
) -> str:
    """Canonical SHA-256 of a split's CSV rows (matches existing provenance)."""

    _validate_split(split)
    rows = load_split(split, root=root, format="csv")
    # Sort rows into a canonical form before hashing.
    canonical = sorted((row["image"], row["text"], row["source"]) for row in rows)
    payload = json.dumps(canonical, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
