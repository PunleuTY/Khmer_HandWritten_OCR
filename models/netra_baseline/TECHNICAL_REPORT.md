# Zero-shot pretrained Netra-OCR baseline

## 1. Project overview

The experiment evaluates line recognition on the official Khmer Handwritten OCR test split.

## 2. Published pretrained model

The original Netra Lab model comes from [Netra-OCR](https://github.com/netra-ai-lab/Netra-OCR) and the [official Hub checkpoint](https://huggingface.co/Darayut/khmer-text-recognition/tree/3c29a40302ee5d6baaf97b50c75ca0421683cd8b). The selected file is `khmerocr_cluster_ar.pth` at revision `3c29a40302ee5d6baaf97b50c75ca0421683cd8b`. Its SHA-256 is `ca47dd49dd72c34585f3d91576ac07bdcde0d87739500426af80df9eecd9a8bf`. The upstream model card lists MIT licensing.

## 3. Architecture

The upstream model card describes a roughly 19-million-parameter line recognizer. A squeeze-and-excitation CNN and Transformer encoder process overlapping image chunks. A bidirectional LSTM smooths features across chunk seams before a Transformer decoder generates text using character clusters for Khmer.

## 4. Zero-shot purpose

The baseline measures the published recognizer on the same split and scoring protocol as the project experiments. The team performed no training or fine-tuning for this model.

## 5. Dataset and official test set

All 217 gold test lines were evaluated. Dataset SHA-256 is `827f3d1fea8b18f0369a926e27c39da3adc48d85fdcb65cf06d4dbd77ad53aaa`, calculated from the CSV and each image in row order.

## 6. Image preprocessing

The package’s native line pipeline converts to grayscale, resizes bilinearly to height 48 with proportional width of at least 50 pixels and uses 100-pixel chunks with 16-pixel overlap. It pads the final chunk with white and normalizes tensors with mean and standard deviation 0.5.

## 7. Inference configuration

Netra-OCR 1.1.0 used recognition-only AR decoding with beam width 3. The official run used NVIDIA GeForce RTX 3050 6GB Laptop GPU and PyTorch 2.13.0+cu130. The model and bundled vocabulary are checksum-verified before inference.

## 8. KHCWER evaluation

Scoring uses the shared `shared.metrics` evaluator (repo root), which matches [KHCWER](https://github.com/keosaly/KHCWER/tree/17e44f03ad14ec34ecb5dc5c0d2abc596dd45ed3) with its CSV parsing, repeated Khmer normalization and KhmerCut segmentation. Overall and per-script values are arithmetic means of unrounded per-line ratios, converted to percentages once. S/D/I counts are supplementary minimum-edit alignments.

## 9. Overall results

**43.57% CER** and **67.93% WER** on 217 lines. The unrounded values and scoring dependencies are in `artifacts/evaluation/evaluation_summary.json`.

## 10. Performance by script

| Reference script | Samples |    CER |    WER |
| ---------------- | ------: | -----: | -----: |
| Khmer            |     215 | 43.43% | 67.83% |
| Latin            |       0 |    N/A |    N/A |
| Mixed            |       2 | 59.61% | 79.17% |
| Other            |       0 |    N/A |    N/A |

## 11. Error analysis

Character errors included 2,147 substitutions, 500 deletions and 624 insertions. Word errors included 824 substitutions, 113 deletions and 274 insertions. Per-line counts, high-error examples and plots are available through the notebook and `artifacts/evaluation/evaluation_details.csv`.

## 12. Limitations

The test set has two mixed lines and zero Latin-only lines. These scores describe the project split and line-recognition task. Potential overlap with upstream training data remains unconfirmed. The authorized test dataset is required to rerun evaluation.

## 13. References

- [Netra Lab’s Netra-OCR project](https://github.com/netra-ai-lab/Netra-OCR)
- [Published model and checkpoint](https://huggingface.co/Darayut/khmer-text-recognition/tree/3c29a40302ee5d6baaf97b50c75ca0421683cd8b)
- [Pinned KHCWER implementation](https://github.com/keosaly/KHCWER/tree/17e44f03ad14ec34ecb5dc5c0d2abc596dd45ed3)
