"""Score a predictions CSV (id, pred) against a manifest with KHCWER metrics (shared by every model).

python -m evaluation.evaluate --pred results/predictions/crnn_test.csv --split test --name crnn

Writes results/metrics/<name>_<split>.json   overall, 95% CI, unseen text, by script, by legibility
       results/metrics/<name>_<split>.lines.csv   per-line gt, pred, CER, WER (error analysis)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.metrics import line_scores

ROOT = Path(__file__).resolve().parents[1]
METRIC = "KHCWER mean per line (keosaly/KHCWER@17e44f0)"


def summarize(df: pd.DataFrame) -> dict:
    if not len(df):
        return {"n": 0, "cer": None, "wer": None, "line_acc": None}
    return {"n": int(len(df)), "cer": float(df.cer.mean()), "wer": float(df.wer.mean()), "line_acc": float(df.exact.mean())}


def bootstrap_ci(values, n=2000, seed=0) -> list:
    """95% confidence interval of the mean, by resampling lines."""
    v = np.asarray(values, dtype=float)
    means = v[np.random.default_rng(seed).integers(0, len(v), size=(n, len(v)))].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def evaluate(pred_csv, split="test", name=None, out_dir=ROOT / "results" / "metrics"):
    gt = pd.read_csv(ROOT / "data" / "manifests" / f"{split}.csv", dtype=str, keep_default_na=False)
    pr = pd.read_csv(pred_csv, dtype=str, keep_default_na=False)
    missing = int((~gt.id.isin(pr.id)).sum())
    if missing:
        print(f"warning: {missing} {split} lines have no prediction; scored as empty")
    df = gt.merge(pr[["id", "pred"]], on="id", how="left").fillna({"pred": ""})
    df = pd.concat([df.reset_index(drop=True),
                    pd.DataFrame([line_scores(p, r) for p, r in zip(df.pred, df.text)])], axis=1)
    train_texts = set(pd.read_csv(ROOT / "data" / "manifests" / "train.csv", dtype=str, keep_default_na=False).text)
    df["seen_text"] = df.text.isin(train_texts)   # sentence also occurs in a training line

    model = name or Path(pred_csv).stem
    res = {"model": model, "split": split, "metric": METRIC,
           "overall": summarize(df), "cer_ci95": bootstrap_ci(df.cer),
           "unseen_text": summarize(df[~df.seen_text]),
           "by_script": {s: summarize(g) for s, g in df.groupby("script")},
           "by_legibility": {s: summarize(g) for s, g in df.groupby("legibility")}}
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{model}_{split}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    df[["id", "text", "pred", "gt_segmented", "pred_segmented", "cer", "wer", "exact", "seen_text",
        "script", "legibility", "writer_id"]].to_csv(out_dir / f"{model}_{split}.lines.csv", index=False, encoding="utf-8-sig")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--name")
    a = ap.parse_args()
    r = evaluate(a.pred, a.split, a.name)
    o, ci = r["overall"], r["cer_ci95"]
    print(f"{r['model']} {a.split}: CER {100*o['cer']:.2f} [95% CI {100*ci[0]:.2f}-{100*ci[1]:.2f}]  "
          f"WER {100*o['wer']:.2f}  exact {100*o['line_acc']:.1f}%  unseen-text CER {100*r['unseen_text']['cer']:.2f}")
