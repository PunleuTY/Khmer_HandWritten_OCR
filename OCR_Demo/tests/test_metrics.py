import csv
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from config import KHCWER_DIR
from evaluation.metrics import calculate_metrics

class ReferenceParity(unittest.TestCase):
    def test_upstream_csv(self):
        import pandas as pd

        fixture = [("same", "same"), ("cat", "cut"), ("a", "ab"), ("abc", "ab"),
                   ("one two", "one three"), ("ខ្មែរ", "ខ្មែ"), ("abc ខ្មែរ", "xyz ខ្មែរ"),
                   ("កេី", "កើ"), ("Cafe\u0301", "Café"), ("a  \t b", "ab"),
                   ("hi!", "hi?"), ("", "a"), ("a", ""), ("", ""), ("   ", "")]
        published = (KHCWER_DIR / "input.csv").read_bytes()
        example_rows = list(csv.reader(io.StringIO(published.decode("utf-8-sig")), delimiter="\t"))[1:]
        examples = [(row[1], row[2]) for row in example_rows if len(row) == 3]
        data = pd.DataFrame(fixture + examples, columns=["gt", "ocr"]).assign(name="fixture")
        with tempfile.TemporaryDirectory(prefix="khcwer-test-") as folder:
            root = Path(folder)
            for name in ("find_cer_wer.py", "khmer_norm.py"):
                shutil.copyfile(KHCWER_DIR / name, root / name)
            for payload in (published, data.to_csv(index=False).encode("utf-8")):
                path = root / "input.csv"
                path.write_bytes(payload)
                run = subprocess.run([sys.executable, "find_cer_wer.py"], cwd=root,
                                     env=dict(os.environ, PYTHONUTF8="1"), capture_output=True,
                                     timeout=60, check=True)
                self.assertIn(b"output_wer_cer.csv", run.stdout)
                inputs = pd.read_csv(path, dtype=str).fillna("")
                outputs = pd.read_csv(root / "output_wer_cer.csv")
                for row, expected in zip(inputs.itertuples(), outputs.itertuples(), strict=True):
                    metrics = calculate_metrics(row.gt, row.ocr)
                    self.assertAlmostEqual(metrics["cer"], expected.CER * 100, places=12)
                    self.assertAlmostEqual(metrics["wer"], expected.WER * 100, places=12)
