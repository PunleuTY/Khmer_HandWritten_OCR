# Standard library imports
import csv
from dataclasses import replace
from pathlib import Path
import unicodedata
import unittest

# Third-party imports
from PIL import Image

# Local imports
from config import ROOT
from shared.metrics import calculate_text_metrics
from inference.registry import MODELS_BY_ID

# Project dataset and evaluation paths
PROJECT = ROOT.parent / "khmer-handwritten-ocr"
DATASET = PROJECT / "dataset"

# Read saved prediction rows for a model evaluation.
def predictions(model):
    path = PROJECT / "results/evaluations" / model / "predictions.csv"
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))

# Tests for model inference behavior.
class InferenceTests(unittest.TestCase):
    # Verify CRNN matches saved evaluation output.
    def test_crnn_parity(self):
        for identifier, saved in [("crnn", "experiment_2_full_fine_tune")]:
            with self.subTest(identifier=identifier):
                entry = MODELS_BY_ID[identifier]
                self.assertTrue(entry.availability()[0])
                model = entry.load()
                # Compare recent dataset predictions with saved rows.
                for row in predictions(saved)[:3]:
                    with Image.open(DATASET / row["image"]) as image:
                        result = entry.predict(image, model)
                    self.assertGreaterEqual(result.recognition_seconds, 0)
                    text = result.text
                    self.assertEqual(unicodedata.normalize("NFC", text), row["predicted_text"])
                    self.assertEqual(len(calculate_text_metrics(row["ground_truth"], text)), 2)

    # Verify the baseline Netra worker predicts consistently and shuts down.
    def test_netra_real_prediction(self):
        entry = MODELS_BY_ID["baseline"]
        self.assertTrue(entry.availability()[0])
        row = predictions("original")[0]
        worker = entry.load()
        try:
            with Image.open(DATASET / row["image"]) as image:
                result = entry.predict(image, worker)
                self.assertEqual(result.text, entry.predict(image, worker).text)
            self.assertGreaterEqual(result.recognition_seconds, 0)
            text = result.text
        finally:
            worker.close()
        self.assertFalse(worker.alive)
        self.assertTrue(any("\u1780" <= char <= "\u17ff" for char in text))
        self.assertEqual(len(calculate_text_metrics(row["ground_truth"], text)), 2)

    # Verify Tesseract CLI inference matches the adapter result.
    def test_tesseract_real_prediction(self):
        entry = MODELS_BY_ID["tesseract"]
        self.assertTrue(entry.availability()[0])
        row = predictions("original")[0]
        from inference.tesseract import executable, predict_cli
        engine = entry.load()
        try:
            with Image.open(DATASET / row["image"]) as image:
                result = entry.predict(image, engine)
                self.assertEqual(result.text, predict_cli(image, (executable(), 13)).text)
            text = result.text
        finally:
            close = getattr(engine, "close", None)
            if close:
                close()
        self.assertTrue(any("\u1780" <= char <= "\u17ff" for char in text))
        self.assertEqual(len(calculate_text_metrics(row["ground_truth"], text)), 2)

    # Check registry ordering and missing-bundle error reporting.
    def test_unavailable_and_missing(self):
        missing_bundle = replace(MODELS_BY_ID["netra_ft"], directory=Path("missing-netra-bundle"))
        self.assertFalse(missing_bundle.availability()[0])
        with self.assertRaisesRegex(RuntimeError, "Missing"):
            missing_bundle.load()
        self.assertEqual(list(MODELS_BY_ID)[5], "netra_ft")
        self.assertEqual(list(MODELS_BY_ID)[4], "model_5")
        self.assertEqual(MODELS_BY_ID["model_5"].adapter, "paddleocr_vl")
        missing = replace(MODELS_BY_ID["crnn"], directory=Path("missing-model-directory"))
        self.assertFalse(missing.availability()[0])
        with self.assertRaisesRegex(RuntimeError, "Missing"):
            missing.load()
