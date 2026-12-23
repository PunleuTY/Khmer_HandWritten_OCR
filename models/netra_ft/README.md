# NetraOCR-FT — fine-tuned NetraOCR for Khmer handwritten text lines

Full fine-tuning of [NetraOCR](https://huggingface.co/Netra-Lab/Netra-OCR) (19.2M parameters, MIT), a Khmer + English
line recognizer pretrained only on synthetic printed text. The published model is also the **baseline of the whole study**.
Fine-tuned model on Hugging Face: [`punleuuu/netraocr-khmer-handwritten`](https://huggingface.co/punleuuu/netraocr-khmer-handwritten).

## Results (test set: 217 gold lines, 6 unseen writers; KHCWER, mean per line)

| Model | Train lines | Test CER % | 95% CI | Test WER % | Exact % | ms/line (CPU) |
| :-- | --: | --: | :-- | --: | --: | --: |
| NetraOCR pretrained (**baseline**) | 0 | 45.78 | 42.35–49.15 | 71.40 | 2.3 | 63 |
| NetraOCR-FT, gold only | 1,606 | 13.71 | 11.59–15.83 | 29.27 | 30.9 | 66 |
| **NetraOCR-FT, gold + public** (submitted) | 12,613 | **12.71** | 10.69–14.80 | **27.12** | **34.6** | 68 |

- Fine-tuning cuts CER by ~72% (paired bootstrap p < 0.001) at no extra inference cost.
- Gold + public vs gold only: −1.0 point, **not significant** (p ≈ 0.22).
- Both fine-tunes start from the published checkpoint; only the training data differs.

Full write-up: [`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md).

## Folder

| Path | Content |
| :-- | :-- |
| `artifacts/evaluation/predictions.csv` | `image_id, gt, prediction` — submitted model, 217 test lines |
| `artifacts/evaluation/prediction_cer_wer.csv` | + per-line `cer`, `wer` |
| `TECHNICAL_REPORT.md` | Method, training, evaluation, results, discussion |
| `train/train_netra-finetune-kaggle.ipynb` | Training + ONNX export + evaluation, end to end (Kaggle, GPU T4) |
| `inference.py` | `run_ocr(image_path, model="ft_all")` → text |
| `artifacts/training/` | Training logs, summary and learning curves |
| `artifacts/evaluation/` | Comparison table, metrics JSON (CI, unseen text, legibility), predictions and score files |
| `shared/` (repo root) | Shared KHCWER scorer: `metrics.py`, `khmer_norm.py` |
| `requirements.txt` | Runtime dependencies |

## Usage

```bash
pip install -r models/netra_ft/requirements.txt
```

Model files are not in git. Put the ONNX bundles here (or set `NETRA_WEIGHTS`):

```
models/netra_ft/weights/netra_ft_all/recognition/    encoder.onnx, decoder_step.onnx, vocab.json, netra-model.json
models/netra_ft/weights/netra_ft_gold/recognition/
```

```python
from models.netra_ft.inference import run_ocr        # or: cd models/netra_ft && from inference import run_ocr
run_ocr("line.png")                    # NetraOCR-FT, gold + public
run_ocr("line.png", model="baseline")  # published NetraOCR (downloads on first use)
```

```bash
python models/netra_ft/inference.py line.png --model ft_gold
```

Re-score a predictions file with the shared scorer: run `python -m shared.metrics input.csv --output output_cer_wer.csv` from the repository root (see `shared/metrics.py`).

## Reproduce training

Open `train/train_netra-finetune-kaggle.ipynb` on Kaggle, add the authorized dataset as an input (the notebook's first cell lists the expected files), set **GPU T4** and
**Internet on**, then *Save & Run All*. It runs the baseline, both fine-tunes (≈15 and ≈36 min), export, scoring and
the comparison table. If ONNX export fails on Kaggle's torch version, predictions fall back to the PyTorch checkpoint
(identical text); export locally with `netra-train export --model best.pth --out weights/<run>/recognition`.

Key settings: full fine-tuning, Adam, lr 1e-4 (1 warm-up epoch, cosine to 1e-6), batch 32, Netra augmentation,
best epoch on validation CER, fp32 on T4. Details: `artifacts/training/training_summary.json`.
