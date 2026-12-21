"""Build clean manifests from the released dataset.

Input : data/raw/{train,val,test}.csv + data/raw/images/ (Khmer_Handwritten_OCR_Dataset.zip)
        data/raw/khmer_hw_ocr_v1.0_gold/*/metadata.csv (script / legibility / writer tags)
Output: data/manifests/{train,train_gold,val,test}.csv and data/manifests/charset.txt
"""
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.metrics import normalize, script_of  # noqa: E402

RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "manifests"


def load(split):
    df = pd.read_csv(RAW / f"{split}.csv", keep_default_na=False)
    df["id"] = df.image.map(lambda p: Path(p).stem)
    df["image"] = df.image.map(lambda p: str(Path("data/raw") / p))
    df["text"] = df.text.map(normalize)
    df["is_gold"] = df.source.eq("khmer_hw_ocr_v1.0_gold")
    meta = pd.read_csv(RAW / "khmer_hw_ocr_v1.0_gold" / split / "metadata.csv", keep_default_na=False)
    meta["id"] = meta.file_name.map(lambda p: Path(p).stem)
    df = df.merge(meta[["id", "script", "legibility", "writer_id"]], on="id", how="left")
    df["script"] = df.script.fillna(df.text.map(script_of))
    df["legibility"] = df.legibility.fillna("unknown")
    df["writer_id"] = df.writer_id.fillna("external")
    return df


def clean(df):
    """Training-data filter: drop empty labels and unreadable / degenerate images."""
    keep = []
    for img, txt in zip(df.image, df.text):
        ok = bool(txt)
        if ok:
            try:
                with Image.open(ROOT / img) as im:
                    w, h = im.size
                ok = h >= 8 and w >= 8 and w / h <= 60
            except Exception:
                ok = False
        keep.append(ok)
    print(f"  cleaning removed {len(df) - sum(keep)} of {len(df)} rows")
    return df[keep]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cols = ["id", "image", "text", "source", "is_gold", "script", "legibility", "writer_id"]
    train = clean(load("train"))
    train[cols].to_csv(OUT / "train.csv", index=False)
    train[train.is_gold][cols].to_csv(OUT / "train_gold.csv", index=False)
    for s in ["val", "test"]:
        load(s)[cols].to_csv(OUT / f"{s}.csv", index=False)  # eval splits are never filtered
    chars = sorted(set("".join(train.text)))
    (OUT / "charset.txt").write_text("\n".join(chars), encoding="utf-8")
    print(f"train={len(train)} gold={train.is_gold.sum()} charset={len(chars)}")


if __name__ == "__main__":
    main()
