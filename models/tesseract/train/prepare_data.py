"""Convert the CSV dataset into Tesseract format: line image (.png) + transcription (.gt.txt)."""
import csv, os, re, sys
from PIL import Image

DATASET = sys.argv[1]
ROOT    = os.path.expanduser("~/khmer-ocr")
GT_DIR  = os.path.join(ROOT, "tesstrain/data/khm_hw-ground-truth")
TEST_DIR = os.path.join(ROOT, "testset")
SPLITS  = os.path.join(ROOT, "splits")
MIN_HEIGHT = 20

for d in (GT_DIR, TEST_DIR, SPLITS):
    os.makedirs(d, exist_ok=True)

for split in ["train", "val", "test"]:
    out_dir = TEST_DIR if split == "test" else GT_DIR
    prefix  = "" if split == "test" else f"{split}_"
    names, seen, skipped_empty, skipped_small = [], set(), 0, 0

    for r in csv.DictReader(open(os.path.join(DATASET, f"{split}.csv"), encoding="utf-8")):
        text = r["text"].strip()
        if not text:
            skipped_empty += 1
            continue
        img = Image.open(os.path.join(DATASET, r["image"]))
        if img.height < MIN_HEIGHT:
            skipped_small += 1
            continue

        base = prefix + os.path.splitext(os.path.basename(r["image"]))[0]
        base = re.sub(r"[^A-Za-z0-9_.-]", "_", base)   # NEW: spaces & odd characters -> "_"
        name, n = base, 1
        while name in seen:
            name, n = f"{base}_{n}", n + 1
        seen.add(name)

        img.convert("RGB").save(os.path.join(out_dir, name + ".png"))
        with open(os.path.join(out_dir, name + ".gt.txt"), "w", encoding="utf-8") as f:
            f.write(text + "\n")
        names.append(name)

    with open(os.path.join(SPLITS, f"{split}.txt"), "w") as f:
        f.write("\n".join(names) + "\n")
    print(f"{split:5}: wrote {len(names):5}  | skipped empty: {skipped_empty}  small: {skipped_small}")
