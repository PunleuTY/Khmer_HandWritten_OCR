# Tesseract-FT — fine-tuned Tesseract for Khmer handwritten text lines

Full fine-tuning of the official Tesseract 5 Khmer model (`khm` from `tessdata_best`, LSTM + CTC, 983,428 parameters, Apache-2.0)
on the team's handwritten line dataset. Training uses Tesseract's own trainer (`lstmtraining`, C++, CPU only) through `tesstrain`.

## Results (test set: 217 gold lines; KHCWER, mean per line)

| Model | Train lines | Test CER % | 95% CI | Test WER % | Exact % | ms/line (CPU) |
| :-- | --: | --: | :-- | --: | --: | --: |
| **Tesseract-FT, gold + public** (150k iterations) | ≈12,600 | **31.86** | 29.45–34.35 | **68.92** | 5.1 | 56 |

- The pretrained `khm` model was only scored with our own scorer (CER without spaces, total-character denominator):
  **80.0% → 32.4%** after fine-tuning, and 213 of 217 test lines improved. It has not been rescored with KHCWER.
- Tesseract is the weakest of the team's fine-tuned models. It is also the smallest (≈1M parameters) and the only one trained on CPU.

Full write-up: [`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md).

## Folder

| Path | Content |
| :-- | :-- |
| `artifacts/evaluation/predictions.csv` | `image_id, gt, prediction`: fine-tuned model, 217 test lines |
| `artifacts/evaluation/prediction_cer_wer.csv` | + per-line `cer`, `wer` (KHCWER) |
| `TECHNICAL_REPORT.md` | Method, training, evaluation, results, error analysis |
| `train/train_tesseract_khmer_finetune.ipynb` | Data preparation, baseline, training, validation curve, test evaluation (Mac, CPU) |
| `train/prepare_data.py` | Converts the dataset CSVs into Tesseract's `.png` + `.gt.txt` line pairs |
| `inference.py` | `run_ocr(image_path)` → text |
| `artifacts/model/khm_handwriting.traineddata` | The fine-tuned model (≈8 MB) |
| `artifacts/evaluation/metrics_tesseract_ft.json` | KHCWER summary: CER, 95% CI, WER, exact match, speed |
| `artifacts/evaluation/summary.json` | Training settings and earlier results |
| `artifacts/evaluation/cer_heatmap_finetuned_vertical.png` | Per-line test CER heatmap (fine-tuned model) |
| `shared/` (repo root) | Shared KHCWER scorer: `metrics.py`, `khmer_norm.py` |
| `requirements.txt` | Python dependencies for scoring |

The model is also on Hugging Face: https://huggingface.co/seaklang/Tesseract

## Usage

Install Tesseract 5 (macOS: `brew install tesseract`; Ubuntu: `sudo apt install tesseract-ocr`), then:

```bash
python models/tesseract/inference.py path/to/line.png
```

Or with Tesseract directly:

```bash
tesseract line.png stdout -l khm_handwriting --tessdata-dir models/tesseract/artifacts/model --psm 13
```

`--psm 13` (raw line) is used because every input is one cropped line. It was chosen on the validation set (75.2% CER for the
base model vs 87.1% with `--psm 7`).

Trained by Phon Seaklang.
