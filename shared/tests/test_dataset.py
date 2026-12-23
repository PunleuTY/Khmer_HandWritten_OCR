# Standard-library imports for dataset tests.
import csv
import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

# Make the repository root importable in tests.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Import dataset helpers under test.
from shared.dataset import (
    DATASET_ENV_VAR,
    DEFAULT_DATASET_PATH,
    EXPECTED_COUNTS,
    fingerprint,
    load_split,
    resolve_dataset_root,
    resolve_image,
    split_paths,
    validate_layout,
)

# Shared sample Khmer text for fixtures.
SAMPLE_TEXT = "ខ្មែរ ស្រុក"


# Write CSV, JSONL and image fixtures for the given splits.
def _write_fixture(root: Path, spec: dict[str, list[tuple[str, str, str]]]) -> None:
    # Create per-split files and folders.
    for split, rows in spec.items():
        images_dir = root / "images" / split
        images_dir.mkdir(parents=True, exist_ok=True)
        # Write CSV rows with the required header.
        with (root / f"{split}.csv").open("w", encoding="utf-8", newline="") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(["image", "text", "source"])
            writer.writerows(rows)
        # Write chat-style JSONL records.
        with (root / f"{split}.jsonl").open("w", encoding="utf-8") as jsonl_file:
            for image, text, source in rows:
                record = {
                    "images": [image],
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "OCR:"},
                                {"type": "image", "image": image},
                            ],
                        },
                        {
                            "role": "assistant",
                            "content": [{"type": "text", "text": text}],
                        },
                    ],
                }
                jsonl_file.write(json.dumps(record, ensure_ascii=False) + "\n")
        # Create placeholder image files.
        for image, _, _ in rows:
            target = root / image
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"fixture-image")


# Return a small three-split fixture specification.
def _fixture_spec() -> dict[str, list[tuple[str, str, str]]]:
    return {
        "train": [
            ("images/train/a.png", "ក", "gold"),
            ("images/train/b.png", "ខ", "gold"),
        ],
        "val": [("images/val/c.png", "គ", "gold")],
        "test": [("images/test/d.png", "ឃ", "gold")],
    }


# Tests for dataset root, path and image resolution.
class ResolutionTests(unittest.TestCase):
    # Explicit path should override the environment variable.
    def test_explicit_path_wins_over_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            explicit = Path(tmp) / "explicit"
            env_path = Path(tmp) / "env"
            with patch.dict(os.environ, {DATASET_ENV_VAR: str(env_path)}):
                self.assertEqual(resolve_dataset_root(explicit), explicit.resolve())
                self.assertEqual(resolve_dataset_root(), env_path.resolve())

    # Default root should be the repository data folder.
    def test_default_is_repo_data_folder(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(DATASET_ENV_VAR, None)
            self.assertEqual(resolve_dataset_root(), DEFAULT_DATASET_PATH.resolve())
            self.assertEqual(
                resolve_dataset_root(),
                (ROOT / "data" / "khmer_handwritten_ocr_dataset").resolve(),
            )

    # Split paths should map to CSV, JSONL and image folders.
    def test_split_paths_and_invalid_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = split_paths("test", root=tmp)
        base = Path(tmp).resolve()
        self.assertEqual(paths["csv"], base / "test.csv")
        self.assertEqual(paths["jsonl"], base / "test.jsonl")
        self.assertEqual(paths["images"], base / "images" / "test")
        with self.assertRaisesRegex(ValueError, "Unknown split"):
            split_paths("dev")

    # Resolve relative record paths and keep absolute paths.
    def test_resolve_image_relative_row_and_absolute(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            row = {"image": "images/test/d.png", "text": "ឃ", "source": "gold"}
            self.assertEqual(resolve_image(row, "test", root=tmp), base / "images/test/d.png")
            self.assertEqual(
                resolve_image("images/test/d.png", root=tmp),
                base / "images/test/d.png",
            )
            absolute = base / "other.png"
            self.assertEqual(resolve_image(str(absolute), root=tmp), absolute)
            with self.assertRaisesRegex(ValueError, "non-empty 'image'"):
                resolve_image({}, root=tmp)
            with self.assertRaisesRegex(ValueError, "Unknown split"):
                resolve_image(row, "dev", root=tmp)


# Tests for loading CSV and JSONL splits.
class LoadTests(unittest.TestCase):
    # Create a temporary dataset fixture.
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        _write_fixture(self.root, _fixture_spec())

    # Clean up the temporary fixture.
    def tearDown(self):
        self._tmp.cleanup()

    # Loading CSV should return image, text and source fields.
    def test_load_csv(self):
        rows = load_split("train", root=self.root)
        self.assertEqual(rows, [
            {"image": "images/train/a.png", "text": "ក", "source": "gold"},
            {"image": "images/train/b.png", "text": "ខ", "source": "gold"},
        ])

    # Loading JSONL should extract assistant text.
    def test_load_jsonl(self):
        rows = load_split("val", root=self.root, format="jsonl")
        self.assertEqual(rows, [
            {"image": "images/val/c.png", "text": "គ", "source": ""},
        ])

    # Missing files should mention the dataset env variable.
    def test_missing_file_error_mentions_env_var(self):
        with self.assertRaises(FileNotFoundError) as caught:
            load_split("test", root=self.root / "absent")
        self.assertIn(DATASET_ENV_VAR, str(caught.exception))

    # Invalid split or format names should raise errors.
    def test_invalid_split_and_format(self):
        with self.assertRaisesRegex(ValueError, "Unknown split"):
            load_split("dev", root=self.root)
        with self.assertRaisesRegex(ValueError, "Unknown format"):
            load_split("train", root=self.root, format="parquet")

    # CSV files missing required columns should fail.
    def test_csv_missing_columns(self):
        (self.root / "val.csv").write_text("image,text\nimages/val/c.png,គ\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "missing columns: source"):
            load_split("val", root=self.root)

    # Malformed JSONL records should raise descriptive errors.
    def test_jsonl_malformed_records(self):
        jsonl = self.root / "val.jsonl"
        # Invalid JSON should be rejected.
        jsonl.write_text("{not json}\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "invalid JSON"):
            load_split("val", root=self.root, format="jsonl")

        # Missing images should be rejected.
        jsonl.write_text(json.dumps({"images": [], "messages": []}) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "missing 'images'"):
            load_split("val", root=self.root, format="jsonl")

        # Missing assistant transcription should be rejected.
        jsonl.write_text(
            json.dumps({"images": ["images/val/c.png"], "messages": []}) + "\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "missing assistant transcription"):
            load_split("val", root=self.root, format="jsonl")


# Tests for dataset layout validation and fingerprints.
class ValidationTests(unittest.TestCase):
    # Create a temporary dataset fixture.
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        _write_fixture(self.root, _fixture_spec())

    # Clean up the temporary fixture.
    def tearDown(self):
        self._tmp.cleanup()

    # Valid fixtures should return per-split row counts.
    def test_valid_fixture_counts(self):
        counts = validate_layout(self.root, expected_counts=None)
        self.assertEqual(counts, {"train": 2, "val": 1, "test": 1})
        counts = validate_layout(self.root, expected_counts={"train": 2, "val": 1, "test": 1})
        self.assertEqual(counts, {"train": 2, "val": 1, "test": 1})

    # Unexpected split counts should raise an error.
    def test_expected_count_mismatch(self):
        with self.assertRaisesRegex(ValueError, "Split 'train' has 2 rows; expected 3"):
            validate_layout(self.root, expected_counts={"train": 3})

    # CSV and JSONL row count differences should fail.
    def test_csv_jsonl_count_mismatch(self):
        lines = (self.root / "val.jsonl").read_text(encoding="utf-8").splitlines()
        (self.root / "val.jsonl").write_text("", encoding="utf-8")
        self.assertEqual(len(lines), 1)
        with self.assertRaisesRegex(ValueError, "count mismatch"):
            validate_layout(self.root, expected_counts=None)

    # Missing image files should fail validation.
    def test_missing_image(self):
        (self.root / "images/val/c.png").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "missing image"):
            validate_layout(self.root, expected_counts=None)

    # Missing dataset roots should fail validation.
    def test_missing_root(self):
        with self.assertRaisesRegex(FileNotFoundError, "Dataset root not found"):
            validate_layout(self.root / "absent", expected_counts=None)

    # Fingerprint should be a deterministic canonical SHA-256.
    def test_fingerprint_is_deterministic_canonical_hash(self):
        rows = load_split("train", root=self.root)
        canonical = sorted((row["image"], row["text"], row["source"]) for row in rows)
        expected = hashlib.sha256(
            json.dumps(canonical, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        self.assertEqual(fingerprint("train", root=self.root), expected)
        self.assertEqual(len(fingerprint("train", root=self.root)), 64)
        with self.assertRaisesRegex(ValueError, "Unknown split"):
            fingerprint("dev", root=self.root)


# Tests that run against the local dataset when present.
class LocalDatasetTests(unittest.TestCase):
    # Skip these tests when the local dataset is absent.
    def setUp(self):
        if not (DEFAULT_DATASET_PATH / "train.csv").is_file():
            self.skipTest("local dataset not available")

    # Local dataset should match expected layout counts.
    def test_layout_counts_and_images(self):
        counts = validate_layout(DEFAULT_DATASET_PATH)
        self.assertEqual(counts, EXPECTED_COUNTS)

    # Local split fingerprints should match official values.
    def test_official_fingerprints(self):
        self.assertEqual(
            fingerprint("train", root=DEFAULT_DATASET_PATH),
            "dbcb337eceea5439b17fdbdef687b0e1da0bb3659f99b751f2f4b58b36b8095c",
        )
        self.assertEqual(
            fingerprint("val", root=DEFAULT_DATASET_PATH),
            "cf8fa03d541a34cb58fd3a67f7559d7740444d916042f50a352454ae652dcdc2",
        )
        self.assertEqual(
            fingerprint("test", root=DEFAULT_DATASET_PATH),
            "ef7c8d19eb3c6f3d2af7c93a3c55cb4af3a5e17e5f7a4bb50e15cd208c6ec04f",
        )


# Allow running this test module directly.
if __name__ == "__main__":
    unittest.main()
