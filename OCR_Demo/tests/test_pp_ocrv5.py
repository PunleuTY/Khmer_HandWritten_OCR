# Standard library imports
import logging
import math
from pathlib import Path
import unittest

# Third-party imports
import cv2
import numpy as np

# Local imports
from config import ROOT
from shared.metrics import calculate_text_metrics
from inference.pp_ocrv5 import load_model, predict, prepare
from inference.pp_ocrv5_decoder import CharacterLM, candidates, rerank, words


# Tests for PaddleOCR-V5 preprocessing, decoding and prediction.
class Stage10Tests(unittest.TestCase):
    # Check image preparation shape, padding and normalization.
    def test_preprocessing(self):
        for h, w in [(40, 80), (20, 1000)]:
            image = np.zeros((h, w, 3), np.uint8)
            image[:, :, 0] = 255
            ok, encoded = cv2.imencode(".png", image)
            self.assertTrue(ok)
            array, ratio = prepare(encoded.tobytes(), 1536, 1.5)
            used = min(1536, math.ceil(48 * (w / h) * 1.5))
            self.assertEqual(array.shape, (1, 3, 48, 1536))
            self.assertAlmostEqual(float(ratio), used / 1536)
            np.testing.assert_array_equal(array[0, :, 0, 0], [1, -1, -1])
            self.assertTrue((array[:, :, :, used:] == 0).all())
            self.assertTrue(np.isfinite(array).all())

    # Check beam candidates, reranking scores and word joining.
    def test_beam_and_rerank(self):
        lm = CharacterLM({"counts": {"": {"ក": 1}}, "order": 5, "smoothing": 12}, ["ក"])
        spec = dict(topk=2, beam=96, alpha=.45, beta=1.35, gamma=2,
                    reverse=4.5, neural_forward=4, neural_reverse=4)
        # Verify decoding for blank and repeated token sequences.
        for ids, expected in [([0, 0], ""), ([1, 1], "ក"), ([1, 0, 1], "កក")]:
            probs = np.eye(2, dtype=np.float32)[ids]
            pool = candidates(probs, ["blank", "ក"], spec, lm)
            self.assertEqual(pool[0][0], expected)
            self.assertEqual(pool, candidates(probs, ["blank", "ក"], spec, lm))
            self.assertTrue(all(math.isfinite(row[1]) for row in pool))
            ranked = rerank(pool, len(ids), spec, lm, {"ក": 1}, np.zeros((len(pool), 2)))
            self.assertIn(ranked[0][1], [row[0] for row in pool])
            self.assertEqual(set(ranked[0][2]), {"visual", "forward", "length", "word", "reverse",
                                                "gru_forward", "gru_reverse"})
        self.assertEqual("".join(words("កម្ពុជា 🌏 Khmer")), "កម្ពុជា🌏Khmer")

    # Run prediction on a real validation line and check output shape.
    def test_real_validation_line(self):
        root = Path("../khmer-handwritten-ocr/dataset")
        import csv
        # Read the first validation row.
        with (root / "val.csv").open(encoding="utf-8-sig", newline="") as handle:
            row = next(csv.DictReader(handle))
        loaded = load_model()
        try:
            with self.assertLogs("inference.pp_ocrv5", level=logging.INFO) as logs:
                result = predict((root / row["image"]).read_bytes(), loaded)
            self.assertGreaterEqual(result.recognition_seconds, 0)
            text = result.text
        finally:
            loaded.close()
        self.assertFalse(loaded.alive)
        self.assertTrue(any("\u1780" <= char <= "\u17ff" for char in text))
        self.assertIn("184", logs.output[0])
        self.assertIn("96, 2", logs.output[0])
        print(row["image"], repr(text), calculate_text_metrics(row["text"], text), logs.output[0])
