# Tesseract-FT: technical report

Author: Phon Seaklang. Part of the team study _Benchmarking Deep Learning Architectures for Khmer Handwritten Text Recognition_.

## 1. Goal

Measure how far Tesseract, the most widely used open-source OCR engine, can be pushed on Khmer handwriting by fine-tuning its
official Khmer model on the team dataset, and compare it with the team's other models on the same test set and scorer (KHCWER).

## 2. Base model

| Item           | Value                                                                                                                       |
| :------------- | :-------------------------------------------------------------------------------------------------------------------------- |
| Engine         | Tesseract 5.5.5 (Homebrew, macOS, Apple Silicon)                                                                            |
| Starting model | `khm.traineddata` from `tessdata_best` (float weights; `tessdata_fast` and `tessdata` are integer and cannot be fine-tuned) |
| Network (VGSL) | `[1,48,0,1 Ct3,3,16 Mp3,3 Lfys64 Lfx96 Lrx96 Lfx384 O1c1]`                                                                  |
| Input          | Grayscale line image, scaled to 48 px high                                                                                  |
| Output         | Softmax over the character set + CTC decoding                                                                               |
| Parameters     | 983,428 (from the training log)                                                                                             |

A 3×3 convolution (16 filters) and 3×3 max-pooling, a vertical LSTM (64) that collapses the height,
then three horizontal LSTMs (forward 96, backward 96, forward 384) and the output layer.

## 3. Data

| Split                            |  Lines |
| :------------------------------- | -----: |
| Train (gold + three public sets) | 12,614 |
| Validation (gold)                |    194 |
| Test (gold)                      |    217 |

`train/prepare_data.py` turns each CSV row into a `.png` image and a `.gt.txt` label, the format `tesstrain` needs.
It replaces characters that break `make` in file names with `_`, converts JPG to PNG, and skips empty labels
and images under 20 px high, leaving about 12,600 training lines.

The training labels contain 59 characters the base model has never seen (for example ឪ, Latin letters, rare vowels and
symbols), so the output layer grows from **152 to 228** units. Only 0.1% of test characters are new.

## 4. Training

| Setting          | Value                                                                 |
| :--------------- | :-------------------------------------------------------------------- |
| Method           | Full fine-tuning: every weight is updated (no frozen layers, no LoRA) |
| Trainer          | Tesseract `lstmtraining` via `tesstrain` (GNU make 4.4.1), CPU only   |
| Learning rate    | 0.0001                                                                |
| Batch size       | 1 line                                                                |
| Iterations       | 150,000 (≈11.9 epochs)                                                |
| Important option | `LANG_TYPE=Indic`                                                     |

**Run 1 failed.** Without `LANG_TYPE=Indic` the character set was re-encoded (code range 152 → 194, null character
moved from 2 to 193), so the old output weights no longer matched their characters and the model learned to output nothing.
**Run 2 fixed it** with `LANG_TYPE=Indic` (code range 152 → 228, null character kept at 2).

Training was continued by calling `lstmtraining` directly from the last checkpoint with a larger `--max_iterations`;
each checkpoint was exported with `--stop_training`.

## 5. Validation curve and stopping

CER on the 194 validation lines (our scorer, no spaces):

| Model          | Val CER % |
| :------------- | --------: |
| Base `khm`     |      75.2 |
| 10k iterations |      39.3 |
| 30k            |      31.9 |
| 60k            |      29.5 |
| 100k           |      27.0 |
| 150k           |      26.1 |

Training stopped at 150k because the last step improved by less than 1 point.

## 6. Evaluation

- Test set: 217 gold lines, never used for training or model choice.
- Inference: `tesseract --psm 13`, one line per call, CPU.
- Official scorer: the team's shared KHCWER evaluator (`shared.metrics` in the repo root, matching commit 17e44f0): normalized text, per-line CER and WER with the longer
  string as denominator, `khmercut` word segmentation for WER, mean over lines.
- 95% CI: bootstrap over test lines (2,000 resamples, seed 0).

## 7. Results

| Model               | Test CER % | 95% CI      | Test WER % | Exact % | ms/line (CPU) |
| :------------------ | ---------: | :---------- | ---------: | ------: | ------------: |
| Tesseract-FT (150k) |  **31.86** | 29.45–34.35 |  **68.92** |     5.1 |            56 |

With our earlier scorer (CER without spaces, total-character denominator) the base model scored 80.0% and the fine-tuned
model 32.4%, a 59.5% relative reduction. 213 of 217 lines improved, 1 got worse and 3 did not change.

## 8. Error analysis (fine-tuned model, our scorer)

- **Look-alike consonants**: ម→ប (12), គ→ក (11), ល↔ស (8 each way).
- **Subscript marker (coeng ្)**: deleted 124 times and inserted 65 times, so stacked consonants are often broken.
- **Vowel ា**: deleted 94 times.
- **Line length** has little effect (31–36% CER across length groups).
- Some test crops contain parts of neighbouring lines, which adds noise.

## 9. Discussion and limitations

- Fine-tuning helps a lot (80% → 32%), but Tesseract stays well behind the team's larger models (about 10–13% CER).
  Its small LSTM (≈1M parameters) and 48 px input leave little room for the variety of handwriting.
- Training on CPU with batch size 1 is slow, so only one configuration was trained.
- The pretrained baseline was not rescored with KHCWER.

## 10. Reproduce

1. Install Tesseract 5, GNU make and wget (`brew install tesseract make wget`).
2. Clone `tesstrain` and download `khm.traineddata` from `tessdata_best`.
3. Run `train/train_tesseract_khmer_finetune.ipynb` from top to bottom.
