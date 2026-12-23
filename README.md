# Khmer Handwritten OCR

Computer Vision course project — CADT, Year 4 (2026)

## Overview

Khmer is a low-resource script with stacked subscripts, vowels and diacritics, and handwritten Khmer OCR remains underexplored. This project fine-tunes and benchmarks five OCR approaches on a new line-level Khmer handwritten dataset collected by the class.

## Dataset

- **Source:** Khmer OCR Dataset — CV Course (15 handwritten pages per student, mainly Khmer with some English terms). Training is supplemented by three external datasets: [Thareah/khmer-handwriting](#ref-thareah), [SoyVitou/khmer-handwritten-dataset-4.2k](#ref-soyvitou), and [LaySopanha/Khmer-Handwritten-Dataset](#ref-laysopanha).
- **Annotation:** line-level bounding boxes and transcriptions in Label Studio, double-checked by two annotators
- **Unit:** one cropped text line + UTF-8 transcription
- **Split:** writer-independent train / val / test (each writer appears in only one split); validation and test contain only the CV Course gold data, while all external samples are merged into train
- See [docs/DATASET.md](docs/DATASET.md) for the dataset contract, counts, normalization, and provenance.

## Models

| Model                             | Approach                             | Training                                                                | Hugging Face model                                                                                                      | Test predictions (CSV)                                                        |
| --------------------------------- | ------------------------------------ | ----------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| **Tesseract**                     | Classical LSTM OCR engine            | Fine-tuned from `khm` with `tesstrain`                                  | [seaklang/Tesseract](https://huggingface.co/seaklang/Tesseract)                                                         | [predictions.csv](models/tesseract/artifacts/evaluation/predictions.csv)      |
| **khmer_handwritten_ocr (CRNN)**  | CNN + BiLSTM + CTC (our model)       | Fine-tuning from khmer_handwritten_ocr model                            | [Sitharath/khmer-handwritten-crnn-ctc-fine-tune](https://huggingface.co/Sitharath/khmer-handwritten-crnn-ctc-fine-tune) | [predictions.csv](models/crnn_ctc/artifacts/evaluation/predictions.csv)       |
| **NetraOCR**                      | CNN-SE + Transformer, Khmer-specific | Full fine-tuning from published checkpoint                              | [punleuuu/netraocr-khmer-handwritten](https://huggingface.co/punleuuu/netraocr-khmer-handwritten)                       | [predictions.csv](models/netra_ft/artifacts/evaluation/predictions.csv)       |
| **PP-OCRv5 Mobile**               | PP-OCRv5 recognizer + CTC            | Pretrained backbone, recognition head retrained with a Khmer dictionary | [thearatheara/PP-OCRv5-Mobile-Khmer-Handwritten](https://huggingface.co/thearatheara/PP-OCRv5-Mobile-Khmer-Handwritten) | [predictions.csv](models/ppocrv5/artifacts/evaluation/predictions.csv)        |
| **PaddleOCR-VL**                  | 0.9B Vision-Language Model           | LoRA fine-tuning                                                        | [LeangChhay/paddleOCR_VL_khmer_handwritting](https://huggingface.co/LeangChhay/paddleOCR_VL_khmer_handwritting)         | [predictions.csv](models/paddleocr_vl/artifacts/evaluation/predictions.csv)   |
| **NetraOCR zero-shot (baseline)** | CNN-SE + Transformer, Khmer-specific | No fine-tuning — original checkpoint                                    | [Darayut/khmer-text-recognition](https://huggingface.co/Darayut/khmer-text-recognition)                                 | [predictions.csv](models/netra_baseline/artifacts/evaluation/predictions.csv) |

## Results

All models were evaluated on the held-out test set of **217 handwritten text lines** (writer-independent split) using the shared KHCWER scorer. CER, WER, and exact-line match results:

| Model                         |  CER (%) |   WER (%) |    Exact Match (%) |
| ----------------------------- | -------: | --------: | -----------------: |
| NetraOCR zero-shot (baseline) |    45.78 |     71.40 |       2.30 (5/217) |
| Tesseract                     |    31.86 |     68.92 |      5.07 (11/217) |
| khmer_handwritten_ocr (CRNN)  |    11.86 |     36.72 |     18.89 (41/217) |
| NetraOCR                      |    12.71 |     27.12 | **34.56 (75/217)** |
| PP-OCRv5 Mobile               | **9.56** | **26.48** |     29.49 (64/217) |
| PaddleOCR-VL                  |    11.33 |     32.06 |     23.96 (52/217) |

Bold indicates the best result for each metric.

## Paper and Slides

- **Paper:** [A Comparative Evaluation of OCR Systems for Khmer Handwritten Text](paper/A_Comparative_Evaluation_of_OCR_Systems_for_Khmer_Handwritten_Text.pdf)
- **Slides:** [CADTY4T1 Computer Vision Project Slide](slides\DSG1_Team01_ComputerVision_Slide.pdf)

## Contributor

- [Srey Sitharath](https://github.com/Sitharath-s)
- [Ty Punleu](https://github.com/PunleuTY)
- [Phon Seaklang](https://github.com/Seaklang)
- [Sam Sotheara](https://github.com/Sotheara437)
- [Song Kimleangchhay](https://github.com/Leangchhay1523)

## Acknowledgements

Course instructors and classmates for the handwriting data collection, data annotation, and data preparation.

## References

### External datasets

1. <a id="ref-thareah"></a>**Thareah/khmer-handwriting** — public Khmer handwriting dataset, Hugging Face: <https://huggingface.co/datasets/Thareah/khmer-handwriting>. All native splits merged into train (2,891 samples).
2. <a id="ref-soyvitou"></a>**SoyVitou/khmer-handwritten-dataset-4.2k** — public 4.2k Khmer handwritten dataset, Hugging Face: <https://huggingface.co/datasets/SoyVitou/khmer-handwritten-dataset-4.2k>. All available splits merged into train (4,202 samples).
3. <a id="ref-laysopanha"></a>**LaySopanha/Khmer-Handwritten-Dataset** — curated Khmer handwritten crops from the CADT capstone project, GitHub: <https://github.com/LaySopanha/Khmer-Handwritten-Dataset>. All samples added to train (3,915 samples).

### Model sources

- **Tesseract:** [tesseract-ocr/tesseract](https://github.com/tesseract-ocr/tesseract)
- **CRNN:** [mengheang/khmer-handwritten-ocr](https://huggingface.co/mengheang/khmer-handwritten-ocr)
- **PP-OCRv5 mobile recognizer:** [PaddlePaddle/PP-OCRv5_mobile_rec](https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_rec)
- **NetraOCR:** [Darayut/khmer-text-recognition](https://huggingface.co/Darayut/khmer-text-recognition)
- **PaddleOCR-VL:** [unsloth/PaddleOCR-VL](https://huggingface.co/unsloth/PaddleOCR-VL)
