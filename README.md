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
- **CER** (primary), **WER** (after Khmer word segmentation), exact-line match
- Text normalized identically for all models (Unicode NFC + Khmer normalization)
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
_To be updated._

## Team
_To be updated._

## Acknowledgements
Course instructors and classmates for the handwriting data collection and annotation. Pretrained models: Tesseract, Netra-OCR (netra-ai-lab), PaddleOCR / PaddleOCR-VL (PaddlePaddle).