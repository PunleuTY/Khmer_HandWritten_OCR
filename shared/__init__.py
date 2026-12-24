"""Shared helpers for the Khmer handwritten OCR project."""

# Re-export shared dataset, normalization and metric helpers.
from .dataset import (
    DATASET_ENV_VAR,
    EXPECTED_COUNTS,
    SPLITS,
    fingerprint,
    load_split,
    resolve_dataset_root,
    resolve_image,
    split_paths,
    validate_layout,
)
from .khmer_norm import clean_and_normalize
from .metrics import calculate_cer, calculate_text_metrics, calculate_wer

# Public API of the shared package.
__all__ = [
    "DATASET_ENV_VAR",
    "EXPECTED_COUNTS",
    "SPLITS",
    "calculate_cer",
    "calculate_text_metrics",
    "calculate_wer",
    "clean_and_normalize",
    "fingerprint",
    "load_split",
    "resolve_dataset_root",
    "resolve_image",
    "split_paths",
    "validate_layout",
]
