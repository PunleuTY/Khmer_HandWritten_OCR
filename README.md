# Benchmarking Classical, CNN-Based, and Vision-Language OCR Models for Khmer Handwritten Text-Line Recognition

Computer Vision course project — CADT, Year 4 (2026)

## Overview
Khmer is a low-resource script with stacked subscripts, vowels and diacritics, and handwritten Khmer OCR remains underexplored. This project fine-tunes and benchmarks five OCR approaches on a new line-level Khmer handwritten dataset collected by the class.

## Dataset
- **Source:** Khmer OCR Dataset — CV Course (15 handwritten pages per student, mainly Khmer with some English terms)
- **Annotation:** line-level bounding boxes and transcriptions in Label Studio, double-checked by two annotators
- **Unit:** one cropped text line + UTF-8 transcription
- **Split:** writer-independent train / val / test (each writer appears in only one split)

## Models

| Model | Approach | Training |
|---|---|---|
| **Tesseract-FT** | Classical LSTM OCR engine | Fine-tuned from `khm` with `tesstrain` |
| **KhmerHW-CRNN** | CNN + BiLSTM + CTC (our model) | Trained from scratch (baseline) |
| **NetraOCR-FT** | CNN-SE + Transformer, Khmer-specific | Full fine-tuning from published checkpoint |
| **PP-OCRv5-FT** | PP-OCRv5 recognizer + CTC | Pretrained backbone, recognition head retrained with a Khmer dictionary |
| **PaddleOCR-VL-LoRA** | 0.9B Vision-Language Model | LoRA fine-tuning |

and we will use the NetraOCR pre-trained as a baseline model to compare in this entire study.
## Methodology
1. **Data preparation:** export Label Studio → line crops + labels (folder, `.gt.txt`, TSV, JSONL formats)
2. **Preprocessing:** grayscale, deskew, denoising, binarization (ablation study)
3. **Training:** same data split, best checkpoint selected on validation CER
4. **Line detection (end-to-end):** classical (MSER / projection profile) vs deep learning (YOLO / DB) detector
5. **Evaluation:** on the held-out test set only

## Evaluation Metrics
- **CER** (primary), **WER** (khmercut word segmentation), exact-line match — computed with the team's shared
  evaluator [KHCWER](https://github.com/keosaly/KHCWER) (commit `17e44f0`, set up by `bash evaluation/setup_khcwer.sh`):
  both texts normalized (whitespace removed, Khmer syllable reordering, NFC); per-line edit distance divided by the
  longer sequence; split score = mean over lines
- 95% confidence interval (bootstrap over lines), CER on test sentences that never occur in training ("unseen text")
- Every model writes `results/predictions/<model>_test.csv` (`id,pred`) and is scored with
  `python -m evaluation.evaluate --pred <csv> --split test --name <model>`
- Cost: parameters, trainable parameters, peak GPU memory, training time, inference speed
- Detection: IoU, precision, recall

## Research Questions
1. Which approach achieves the lowest CER on Khmer handwritten lines?
2. How much does pretraining help compared with training from scratch?
3. What is the trade-off between accuracy and computational cost?

## Repository Structure
```
├── data/              # dataset scripts (raw data not committed)
├── preprocessing/     # image processing & line cropping
├── models/
│   ├── tesseract/
│   ├── crnn/
│   ├── netra/
│   ├── ppocrv5/
│   └── paddleocr_vl/
├── evaluation/        # shared CER/WER evaluator
├── notebooks/         # experiments & analysis
└── results/           # metrics, plots, tables
```

## Environment
- Inference / evaluation: local CPU (macOS)
- Training: Kaggle / Colab GPU (T4)

## Results

### NetraOCR (baseline and fine-tuning)
Same NetraOCR architecture (19.2M params, all trainable), tokenizer, recipe (Adam, lr 1e-4, cosine, batch 32) and
greedy decoding for every row; **only the fine-tuning data differs**. Trained on a Kaggle Tesla T4 (fp32), best epoch
selected on validation CER, test scored once (217 gold lines, 6 writers unseen in training).

| Model | Train lines | Test CER % | 95% CI | Test WER % | Exact % | Best / total epochs | Train time |
|---|---:|---:|---|---:|---:|---|---|
| NetraOCR pretrained (**baseline**) | 0 | 45.78 | 42.35–49.15 | 71.40 | 2.3 | – | – |
| NetraOCR-FT, gold only | 1,606 | 13.71 | 11.59–15.83 | 29.27 | 30.9 | 13 / 18 | 14.6 min |
| NetraOCR-FT, gold + public | 12,613 | **12.71** | 10.69–14.80 | **27.12** | **34.6** | 7 / 10 | 35.8 min |

- **Fine-tuning cuts CER by ~70%** (paired bootstrap: −32.1 / −33.1 points, both p < 0.001).
- **Gold + public vs gold only: −1.0 point, not significant** (95% CI −0.6 to +2.5, p ≈ 0.22): the 1,606 in-domain
  lines give nearly all of the gain; most of the 11k public lines are short word crops in a different style.
- **No leakage effect:** CER on test sentences unseen in training is 13.91 / 13.15.
- **Writer variation dominates:** per-writer test CER ranges from 7% to 31% (gold + public).

Full table (incl. CPU speed, legibility breakdown): `results/netra_results.md` · per-line errors:
`results/metrics/<model>_test.lines.csv` · curves: `results/learning_curves.png`.
Reproduce: `notebooks/2026-12-21-netra-finetune-kaggle.ipynb` (Kaggle GPU) or `bash models/netra/run_all.sh` (local).

## Team
_To be updated._

## Acknowledgements
Course instructors and classmates for the handwriting data collection and annotation. Pretrained models: Tesseract, Netra-OCR (netra-ai-lab), PaddleOCR / PaddleOCR-VL (PaddlePaddle).