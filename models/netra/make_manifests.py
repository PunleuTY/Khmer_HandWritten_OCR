"""Write Netra-format manifests (image,text; paths relative to the CSV) from data/manifests/."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC, OUT = ROOT / "data" / "manifests", ROOT / "data" / "netra"

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ["train", "train_gold", "val", "test"]:
        df = pd.read_csv(SRC / f"{name}.csv", keep_default_na=False)
        df["image"] = df.image.map(lambda p: "../../" + p)
        df[["image", "text"]].to_csv(OUT / f"{name}.csv", index=False)
        print(name, len(df))
