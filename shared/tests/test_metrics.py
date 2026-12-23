# Standard-library imports for metrics tests.
import ast
import csv
import json
import os
import subprocess
import sys
import tempfile
import unicodedata
import unittest
from pathlib import Path

# Make the repository root importable in tests.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Import normalization and metric helpers under test.
from shared.khmer_norm import clean_and_normalize
from shared.metrics import (
    calculate_cer,
    calculate_text_metrics,
    calculate_wer,
    evaluate_file,
    read_evaluation_rows,
    score_prediction,
)


# Tests for canonical Khmer text normalization.
class KhmerNormalizationTests(unittest.TestCase):
    # Coeng ta should map to coeng da and spaces should be removed.
    def test_replaces_coeng_ta_and_removes_spaces(self):
        self.assertEqual(clean_and_normalize("សួស្តី"), "សួស្ដី")
        self.assertEqual(clean_and_normalize("ក ម្ពុ ជា"), "កម្ពុជា")

    # Zero-width spaces should be removed and output normalized to NFC.
    def test_removes_zero_width_space_and_is_nfc(self):
        normalized = clean_and_normalize("ខ្មែរ\u200b")
        self.assertEqual(normalized, "ខ្មែរ")
        self.assertTrue(unicodedata.is_normalized("NFC", normalized))

    # Empty, blank and non-string inputs should be preserved.
    def test_empty_and_blank_inputs_preserve_previous_behaviour(self):
        self.assertEqual(clean_and_normalize(""), "")
        self.assertEqual(clean_and_normalize("   "), "   ")
        self.assertIsNone(clean_and_normalize(None))


# Tests for CER, WER and prediction scoring.
class ScoreTests(unittest.TestCase):
    # CER should match known edit-distance values.
    def test_cer_known_values(self):
        self.assertEqual(calculate_cer("abc", "abc"), 0.0)
        self.assertAlmostEqual(calculate_cer("abc", "abd"), 1 / 3)
        self.assertEqual(calculate_cer("abc", ""), 1.0)
        self.assertEqual(calculate_cer("", ""), 0.0)
        self.assertEqual(calculate_cer("ក ម្ពុ", "កម្ពុ"), 0.0)

    # WER should match known edit-distance values.
    def test_wer_known_values(self):
        self.assertEqual(calculate_wer([], []), 0.0)
        self.assertEqual(calculate_wer(["a"], ["a"]), 0.0)
        self.assertAlmostEqual(calculate_wer(["a", "b"], ["a", "c"]), 0.5)
        self.assertEqual(calculate_wer([], ["a"]), 1.0)

    # Combined metrics should be zero for matches and positive otherwise.
    def test_text_metrics_identical_and_different(self):
        cer, wer = calculate_text_metrics("ខ្មែរ ស្រុក", "ខ្មែរ ស្រុក")
        self.assertEqual((cer, wer), (0.0, 0.0))
        cer, wer = calculate_text_metrics("ខ្មែរ ស្រុក", "ខ្មែរ")
        self.assertGreater(cer, 0.0)
        self.assertGreater(wer, 0.0)

    # Scored prediction rows should contain all output fields.
    def test_score_prediction_row_shape(self):
        row = score_prediction("line_1", "ខ្មែរ", "ខ្មែរ")
        self.assertEqual(row, {
            "image_id": "line_1",
            "gt": "ខ្មែរ",
            "prediction": "ខ្មែរ",
            "cer": 0.0,
            "wer": 0.0,
        })


# Tests for reading CSV and JSONL evaluation inputs.
class InputTests(unittest.TestCase):
    # CSV input should accept ocr and legacy id columns.
    def test_csv_accepts_ocr_column_and_legacy_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.csv"
            path.write_text("name,gt,ocr\nline_1,ខ្មែរ,ខ្មែរ\n", encoding="utf-8")
            rows = read_evaluation_rows(path)
        self.assertEqual(rows, [{
            "image_id": "line_1",
            "gt": "ខ្មែរ",
            "prediction": "ខ្មែរ",
        }])

    # CSV input should require gt and prediction columns.
    def test_csv_requires_gt_and_prediction(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Missing gt column should fail.
            no_gt = Path(tmp) / "no_gt.csv"
            no_gt.write_text("prediction\nabc\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "must contain a 'gt' column"):
                read_evaluation_rows(no_gt)

            # Missing prediction column should fail.
            no_pred = Path(tmp) / "no_pred.csv"
            no_pred.write_text("gt\nabc\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "must contain a 'prediction' or 'ocr' column"):
                read_evaluation_rows(no_pred)

    # JSONL messages should match predictions supplied by CSV.
    def test_jsonl_dataset_messages_with_predictions_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Create a dataset record and a matching predictions CSV.
            dataset = Path(tmp) / "test.jsonl"
            record = {
                "images": ["images/test/line_01.png"],
                "messages": [
                    {"role": "user", "content": [
                        {"type": "text", "text": "OCR:"},
                        {"type": "image", "image": "images/test/line_01.png"},
                    ]},
                    {"role": "assistant", "content": [
                        {"type": "text", "text": "ខ្មែរ ស្រុក"},
                    ]},
                ],
            }
            dataset.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
            predictions = Path(tmp) / "predictions.csv"
            predictions.write_text(
                "image_id,gt,prediction\nline_01,ខ្មែរ ស្រុក,ខ្មែរ\n",
                encoding="utf-8",
            )

            rows = evaluate_file(dataset, predictions)

        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["image_id"], "line_01")
        self.assertEqual(row["gt"], "ខ្មែរ ស្រុក")
        self.assertEqual(row["prediction"], "ខ្មែរ")
        expected_cer, expected_wer = calculate_text_metrics("ខ្មែរ ស្រុក", "ខ្មែរ")
        self.assertEqual((row["cer"], row["wer"]), (expected_cer, expected_wer))

    # Flat JSONL with inline prediction should be scored.
    def test_flat_jsonl_with_inline_prediction(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "flat.jsonl"
            path.write_text(
                json.dumps({"image_id": "a", "gt": "abc", "prediction": "abc"}) + "\n",
                encoding="utf-8",
            )
            rows = evaluate_file(path)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["cer"], 0.0)
        self.assertEqual(rows[0]["wer"], 0.0)

    # JSONL records without predictions should report the record number.
    def test_jsonl_without_prediction_reports_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "missing.jsonl"
            path.write_text(
                json.dumps({"image_id": "a", "gt": "abc"}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "record 1 has no prediction"):
                evaluate_file(path)


# Tests for the metrics command-line interface.
class CliTests(unittest.TestCase):
    # CLI should write scored rows to the output CSV.
    def test_cli_writes_metrics_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            input_path = Path(tmp) / "input.csv"
            output_path = Path(tmp) / "output.csv"
            input_path.write_text(
                "image_id,gt,prediction\nline_1,abc,abc\nline_2,abc,abd\n",
                encoding="utf-8",
            )
            result = subprocess.run(
                [sys.executable, "-m", "shared.metrics", str(input_path), "--output", str(output_path)],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("Saved metrics for 2 rows", result.stdout)
            with output_path.open(encoding="utf-8", newline="") as output_file:
                rows = list(csv.DictReader(output_file))
        self.assertEqual([row["image_id"] for row in rows], ["line_1", "line_2"])
        self.assertEqual(rows[0]["cer"], "0.0")
        self.assertAlmostEqual(float(rows[1]["cer"]), 1 / 3)
        self.assertEqual(list(rows[0].keys()), ["image_id", "gt", "prediction", "cer", "wer"])


# Tests for parity with the pinned KHCWER implementation.
class UpstreamParityTests(unittest.TestCase):
    # Locate a local KHCWER checkout, if available.
    def _find_khcwer_dir(self) -> Path | None:
        candidates = []
        if os.environ.get("KHCWER_DIR"):
            candidates.append(Path(os.environ["KHCWER_DIR"]))
        # Fall back to common repository locations.
        candidates.extend([
            ROOT / "external" / "KHCWER",
            ROOT / "KHCWER",
            ROOT / "OCR_Demo" / "KHCWER",
        ])
        for candidate in candidates:
            if (candidate / "find_cer_wer.py").is_file() and (candidate / "khmer_norm.py").is_file():
                return candidate
        return None

    # CER results should match pinned KHCWER when available.
    def test_matches_pinned_khcwer_when_available(self):
        reference_dir = self._find_khcwer_dir()
        # Skip when the reference checkout is unavailable.
        if reference_dir is None:
            self.skipTest("KHCWER checkout not available")
        try:
            import Levenshtein
        except ImportError:
            self.skipTest("Levenshtein not installed")

        # Load reference normalizer and scoring functions.
        namespace = {"Levenshtein": Levenshtein}
        normalizer = reference_dir / "khmer_norm.py"
        source = reference_dir / "find_cer_wer.py"
        exec(compile(normalizer.read_text(encoding="utf-8-sig"), str(normalizer), "exec"), namespace)
        tree = ast.parse(source.read_text(encoding="utf-8-sig"), filename=str(source))
        tree.body = [
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name in {"calculate_cer", "calculate_wer"}
        ]
        exec(compile(tree, str(source), "exec"), namespace)

        pairs = [("abc", "abc"), ("ខ្មែរ ស្រុក", "ខ្មែរ"), ("សួស្តី", "សួស្ដី")]
        for gt, prediction in pairs:
            self.assertAlmostEqual(
                calculate_cer(gt, prediction),
                namespace["calculate_cer"](gt, prediction),
            )


# Allow running this test module directly.
if __name__ == "__main__":
    unittest.main()
