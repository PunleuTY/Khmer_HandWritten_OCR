"""Collect results/metrics/*.json + training logs into results/netra_results.md (+ .csv) and learning_curves.png."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
RUNS = {  # metrics name -> (label, training run folder or None, training manifest or None)
    "netra_zeroshot": ("NetraOCR pretrained (baseline)", None, None),
    "netra_ft_gold": ("NetraOCR-FT, gold only", "runs/netra_ft_gold", "train_gold"),
    "netra_ft_all": ("NetraOCR-FT, gold + public", "runs/netra_ft_all", "train"),
}
NOTE = ("CER/WER: KHCWER (keosaly/KHCWER@17e44f0), mean per line, normalized by the longer string. "
        "Test = 217 gold lines from 6 writers unseen in training. 95% CI: bootstrap over lines. "
        "Unseen text: test lines whose sentence does not occur in any training line. "
        "Best epoch selected on validation CER (NetraOCR's own scorer); test scored once. "
        "Same NetraOCR architecture and recipe for every row; only the fine-tuning data differs "
        "(epochs/patience 20/5 for gold, 10/3 for gold + public). Inference speed: ONNX Runtime, greedy decoding, CPU.")


def pct(x):
    return "-" if x is None else f"{100 * x:.2f}"


def load(model, split):
    f = RES / "metrics" / f"{model}_{split}.json"
    return json.loads(f.read_text()) if f.exists() else None


def main():
    base = load("netra_zeroshot", "test")
    rows = []
    for key, (label, run, manifest) in RUNS.items():
        t, v = load(key, "test"), load(key, "val")
        if t is None:
            continue
        sp = RES / "predictions" / f"{key}_test.speed.json"
        ms = f"{json.loads(sp.read_text())['ms_per_line']:.0f}" if sp.exists() else "-"
        n_train = len(pd.read_csv(ROOT / "data" / "manifests" / f"{manifest}.csv")) if manifest else 0
        ep = best = mins = dev = "-"
        if run and (ROOT / run / "metrics.csv").exists():
            h = pd.read_csv(ROOT / run / "metrics.csv")
            ep, best, mins = len(h), int(h.loc[h.val_cer.idxmin(), "epoch"]), f"{h.minutes.sum():.1f}"
            info = ROOT / run / "run_info.json"   # written by the Kaggle notebook / backup script
            gpu = json.loads(info.read_text()).get("gpu", "") if info.exists() else ""
            dev = gpu.splitlines()[0].split(",")[0] if gpu and "none" not in gpu.lower() else "CPU"
        o, leg, c = t["overall"], t.get("by_legibility", {}), t["overall"]["cer"]
        ci = t.get("cer_ci95")
        rows.append({
            "Model": label, "Train lines": n_train,
            "Test CER %": pct(c), "95% CI": f"[{pct(ci[0])}, {pct(ci[1])}]" if ci else "-",
            "Test WER %": pct(o["wer"]), "Exact %": pct(o["line_acc"]),
            "CER unseen text %": pct(t.get("unseen_text", {}).get("cer")),
            "CER clear %": pct(leg.get("clear", {}).get("cer")),
            "CER partly unclear %": pct(leg.get("partly unclear", {}).get("cer")),
            "Val CER %": pct(v["overall"]["cer"]) if v else "-",
            "ms/line (CPU)": ms, "Best/total epochs": f"{best}/{ep}", "Train min": mins, "Train device": dev,
            "Rel. CER reduction vs baseline": "-" if key == "netra_zeroshot" or not base
            else f"{100 * (base['overall']['cer'] - c) / base['overall']['cer']:.1f}%",
        })
    table = pd.DataFrame(rows)
    table.to_csv(RES / "netra_results.csv", index=False)
    (RES / "netra_results.md").write_text(table.to_markdown(index=False) + "\n\n" + NOTE + "\n")
    print(table.to_markdown(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    for key, (label, run, _) in RUNS.items():
        if run and (ROOT / run / "metrics.csv").exists():
            h = pd.read_csv(ROOT / run / "metrics.csv")
            ax.plot(h.epoch, 100 * h.val_cer, marker="o", label=label)
    ax.set_xlabel("epoch"); ax.set_ylabel("validation CER % (NetraOCR scorer)"); ax.grid(alpha=.3)
    ax.set_title("Fine-tuning NetraOCR on Khmer handwriting"); ax.legend()
    fig.tight_layout(); fig.savefig(RES / "learning_curves.png", dpi=150)


if __name__ == "__main__":
    main()
