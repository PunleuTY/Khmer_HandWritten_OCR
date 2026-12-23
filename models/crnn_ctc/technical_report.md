# Khmer handwritten line recognition

## 1. Project overview

Two fine-tuning strategies were compared on a pretrained Khmer line recognizer. The task uses cropped text lines.

## 2. Original pretrained model and source

The starting checkpoint and architecture are from [mengheang’s Khmer handwritten OCR](https://huggingface.co/mengheang/khmer-handwritten-ocr). The published model terms are CC BY-NC 4.0. The original source and configuration are included in `pretrained/`. The original initialization weights are an external training dependency.

## 3. Model architecture

A CNN feature extractor feeds a two-layer bidirectional LSTM and a linear CTC classifier. Both fine-tuned runs have 9,455,030 parameters.

## 4. Dataset overview and splits

The line-image dataset has 12,614 train, 194 validation and 217 test rows. The latter two use the internal gold set. The training audit retained 12,611 lines after one blank annotation and two infeasible CTC alignments. See the [dataset provenance](dataset_provenance.md).

## 5. Image and text preprocessing

Images are converted to grayscale and bilinearly resized to height 64. Width is rounded proportionally and constrained to 16–1800 pixels. Pixels are scaled by 255. Training batches use white padding and packed recurrent sequences. Training labels use NFC. Recognition uses the author’s greedy CTC decoder.

## 6. Vocabulary handling

Both runs preserve CTC blank 0 and 241 original character IDs and append ÷, …, → and − in that order. The final classifier has 246 outputs.

## 7. Fine-tuning strategies

Experiment 1 freezes the CNN and trains the BiLSTM and classifier (3,280,118 parameters). Experiment 2 trains all layers. Both start from the original pretrained model with identical seeded vocabulary expansion.

## 8. Training configurations

Both runs used two GPU ranks, 32 images per GPU, FP16 autocast with FP32 CTC, AdamW with 0.0001 weight decay, OneCycleLR with 0.0001 peak learning rate, 30% warm-up, cosine annealing and division factors of 25 and 10,000. Gradient clipping was 1, seed 42, patience five and the epoch cap 20.

## 9. Training results

| Experiment | Epochs run | Best epoch | Best validation CER |
|---|---:|---:|---:|
| Freeze CNN | 20 | 18 | 16.76% |
| Full fine-tuning | 18 | 13 | 12.65% |

These validation scores are the training notebook’s checkpoint-selection metric. Histories, summaries and curves are in `artifacts/training/`.

## 10. Final model selection

Experiment 2 has the lower validation CER. Its epoch-13 checkpoint is the only model selected for publication. SHA-256 is `d856a25d284ab8e6dbec45ab900bc66acc2a44642195bfac2f3ab25062eb4a81`.

## 11. Evaluation methodology

The official test scores use KHCWER commit `17e44f03ad14ec34ecb5dc5c0d2abc596dd45ed3`. The shared `shared.metrics` evaluator reproduces the pinned KHCWER CSV parsing, Khmer normalization and repeated normalization, KhmerCut segmentation, and ratio denominators. Overall and script-level scores are averages of unrounded per-line ratios, converted to percentages once. S/D/I counts are supplementary minimum-edit alignments. Test fingerprint is `827f3d1fea8b18f0369a926e27c39da3adc48d85fdcb65cf06d4dbd77ad53aaa`.

## 12. Final evaluation results

| CRNN | CER | WER |
|---|---:|---:|
| Experiment 2 (selected) | 11.87% | 36.72% |

The selected model was evaluated on all 217 official test rows.

## 13. Performance by script

| Reference script | Samples | CER | WER |
|---|---:|---:|---:|
| Khmer | 215 | 11.75% | 36.32% |
| Latin | 0 | N/A | N/A |
| Mixed | 2 | 24.34% | 80.00% |
| Other | 0 | N/A | N/A |

## 14. Error analysis

The selected model recorded 518 character substitutions, 216 deletions and 114 insertions. At word level there were 495 substitutions, 31 deletions and 119 insertions. See `artifacts/evaluation/experiment_2_full_fine_tune/evaluation_details.csv` for per-line counts and the notebook for successful and high-error examples.

## 15. Inference instructions

From this folder, run `python inference.py --image path/to/line.png --model-dir path/to/model --device cpu`. A compatible CUDA setup can use `--device cuda`.

## 16. Limitations

The test set contains two mixed lines and zero Latin-only or Other lines, so per-script coverage is limited. Potential data overlap with the original author's training data remains unconfirmed. Authorized dataset access is required. Separate publication rights for the transcriptions require confirmation.

## 17. References

- [Original architecture and checkpoint](https://huggingface.co/mengheang/khmer-handwritten-ocr)
- [KHCWER source](https://github.com/keosaly/KHCWER/tree/17e44f03ad14ec34ecb5dc5c0d2abc596dd45ed3)
- [Dataset provenance](dataset_provenance.md)
