"""Netra-OCR inference on a split -> predictions CSV (id, pred) + speed JSON.

Zero-shot baseline (published model):
  python -m models.netra.predict --split test --out results/predictions/netra_zeroshot_test.csv
Fine-tuned (ONNX bundle from training/export.sh):
  python -m models.netra.predict --split test --bundle weights/netra_ft/recognition --out results/predictions/netra_ft_test.csv
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bundle", default=None, help="fine-tuned recognizer folder; default = published model")
    ap.add_argument("--device", default="cpu", help="ONNX Runtime device (cpu keeps timings comparable)")
    a = ap.parse_args()

    from netra_ocr.inference import Recognizer
    from netra_ocr.models import source
    rec = Recognizer(a.bundle or source("ar"), device=a.device)  # greedy AR decoding for both
    df = pd.read_csv(ROOT / "data" / "manifests" / f"{a.split}.csv")
    preds, t0 = [], time.perf_counter()
    for p in tqdm(df.image, desc="netra"):
        preds.append(rec(Image.open(ROOT / p).convert("RGB")).text)
    secs = time.perf_counter() - t0

    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": df.id, "pred": preds}).to_csv(out, index=False)
    speed = {"lines": len(df), "seconds": secs, "ms_per_line": 1000 * secs / len(df), "device": a.device}
    out.with_suffix(".speed.json").write_text(json.dumps(speed, indent=2))
    print(speed)


if __name__ == "__main__":
    main()
