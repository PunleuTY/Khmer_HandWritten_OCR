# PaddleOCR-VL LoRA — Khmer handwritten line OCR

LoRA fine-tuning of [PaddleOCR-VL-0.9B](https://huggingface.co/unsloth/PaddleOCR-VL) for cropped Khmer handwritten text lines. The adapter is published as [`LeangChhay/paddleOCR_VL_khmer_handwritting`](https://huggingface.co/LeangChhay/paddleOCR_VL_khmer_handwritting).

## Results (official test: 217 gold lines; KHCWER, mean per line)

| Model | Trainable parameters | Test CER % | Test WER % | Exact match % |
| :-- | --: | --: | --: | --: |
| **PaddleOCR-VL-LoRA** (2 epochs) | 15,190,016 | **11.33** | **32.06** | **23.96** (52/217) |

- Mean CER 11.33%, median CER 8.33%; mean WER 32.06%.
- Full methods, metrics, limitations and artifact notes: [`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md).

## Folder

| Path | Content |
| :-- | :-- |
| `train/train_khmer-handwritten-ocr.ipynb` | LoRA training notebook (Kaggle, Tesla T4) |
| `inference.py` | `run_ocr(image_path)` → text using the Hub adapter and base processor |
| `TECHNICAL_REPORT.md` | Method, training, evaluation, results and analysis |
| `artifacts/evaluation/predictions.csv` | Canonical `image_id, gt, prediction` for the 217 test lines |
| `artifacts/evaluation/prediction_cer_wer.csv` | Per-line CER/WER produced by `shared.metrics` |
| `artifacts/evaluation/test_cer_heatmap.png` | Per-image CER heatmap |
| `artifacts/evaluation/test_evaluation_results.html` | Interactive per-image results table |
| `artifacts/training/training_log.csv` | Per-step training and validation log |
| `artifacts/training/training_summary.json` | Run configuration, timings and final metrics |
| `shared/` (repo root) | Shared KHCWER scorer: `metrics.py`, `khmer_norm.py` |

## Inference

`inference.py` loads the published LoRA adapter with Unsloth/Transformers and the image processor from the `unsloth/PaddleOCR-VL` base model. It expects one cropped handwritten line and uses the `OCR:` prompt.

```python
from models.paddleocr_vl.inference import run_ocr

print(run_ocr("line.png"))
```

Requires Python 3.11 with `torch`, `transformers`, `unsloth`, `PaddleOCR-VL` model code and the adapter's dependencies; use a compatible PyTorch build for CPU or CUDA. The adapter and base processor are resolved from the Hugging Face Hub or a local cache. Generation uses `max_new_tokens=512`, `temperature=1.5`, `min_p=0.1` and `use_cache=False`.
