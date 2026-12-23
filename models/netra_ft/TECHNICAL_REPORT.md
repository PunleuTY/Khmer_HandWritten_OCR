# Fine-Tuning NetraOCR for Khmer Handwritten Text-Line Recognition

CADT Computer Vision course project, Year 4 (2026) · NetraOCR part of _Benchmarking Classical, CNN-Based, and Vision-Language OCR Models for Khmer Handwritten Text-Line Recognition_

Author: Ty Punleu · Date: 21 December 2026

---

## 0. Executive Summary

Full fine-tuning of NetraOCR, a 19.2M-parameter Khmer and English text-line recognizer trained only on synthetic printed text, cuts the character error rate (CER) on Khmer handwriting from **45.78% to 12.71%** (72% relative reduction).

| Model                                            | Train lines | Test CER % | 95% CI      | Test WER % |  Exact % |
| :----------------------------------------------- | ----------: | ---------: | :---------- | ---------: | -------: |
| NetraOCR pretrained (**study baseline**)         |           0 |      45.78 | 42.35–49.15 |      71.40 |      2.3 |
| NetraOCR-FT, gold only                           |       1,606 |      13.71 | 11.59–15.83 |      29.27 |     30.9 |
| **NetraOCR-FT, gold + public** (submitted model) |      12,613 |  **12.71** | 10.69–14.80 |  **27.12** | **34.6** |

- Fine-tuning helps on almost every line (paired bootstrap p < 0.001).
- 1,606 in-domain gold lines give about 97% of the gain; adding 11,007 public lines improves CER by a further 1.0 point, which is **not significant** (p ≈ 0.22).
- Inference cost is unchanged: 63–68 ms per line on a laptop CPU for all three models.
- All numbers use the team's shared KHCWER evaluator (`shared.metrics`), the same as the other models in the repository.

The submitted predictions are those of **NetraOCR-FT, gold + public**: `artifacts/evaluation/predictions.csv` and `artifacts/evaluation/prediction_cer_wer.csv`.

---

## 1. Model

### 1.1 Base model

| Property           | Value                                                                                              |
| :----------------- | :------------------------------------------------------------------------------------------------- |
| Model              | [Netra-Lab/Netra-OCR](https://huggingface.co/Netra-Lab/Netra-OCR), published cluster-AR checkpoint |
| Licence            | MIT                                                                                                |
| Parameters         | 19,198,597                                                                                         |
| Pretraining data   | ~1.3 million synthetic **printed** lines (Khmer + English)                                         |
| Published accuracy | 0.96% CER on the printed KHOB benchmark                                                            |
| Code               | [netra-ai-lab/Netra-OCR](https://github.com/netra-ai-lab/Netra-OCR), commit `5170c7e`              |

### 1.2 Architecture

```
line image
 → Preprocessing: grayscale → resize to 48 px high → 100 px chunks, 16 px overlap → normalize
 → CNN encoder with Squeeze-and-Excitation: 7 conv layers (64→512 channels), per chunk
 → Transformer encoder: patch projection + 2 layers (d = 384), context inside each chunk
 → Merger: chunks joined with global position embeddings; BiLSTM smooths chunk seams
 → Transformer decoder: 2 layers, autoregressive, 2,101 tokens (Khmer clusters + Latin characters)
 → Post-processing: removal of runaway repeats and control characters → text
```

- **Chunking** lets a fixed-size encoder read lines of any width.
- The **cluster tokenizer** emits a whole Khmer cluster (consonant + subscript + vowel) as one token. Clusters outside the vocabulary become `<unk>`.
- The **autoregressive decoder** acts as a built-in language model of Khmer spelling, but an early error can cascade.

### 1.3 Fine-tuned artifacts

| Artifact                                                                             | Location                                                                                            |
| :----------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------- |
| PyTorch checkpoints                                                                  | `best.pth` per run (not in git, 77 MB each)                                                         |
| ONNX bundles (`encoder.onnx`, `decoder_step.onnx`, `vocab.json`, `netra-model.json`) | `weights/netra_ft_all/recognition/`, `weights/netra_ft_gold/recognition/` (not in git, ~78 MB each) |

---

## 2. Dataset

### 2.1 Sources

| Source                                  | Lines | Used in          | Content                                 | Median label (chars) |
| :-------------------------------------- | ----: | :--------------- | :-------------------------------------- | -------------------: |
| khmer_hw_ocr_v1.0_gold (class dataset)  | 2,017 | train, val, test | Full notebook lines, double-annotated   |                   34 |
| LaySopanha/Khmer-Handwritten-Dataset    | 3,915 | train            | Lessons, homework, exams; short phrases |                   16 |
| SoyVitou/khmer-handwritten-dataset-4.2k | 4,201 | train            | Mostly single words                     |                    9 |
| Thareah/khmer-handwriting               | 2,891 | train            | Long notebook lines                     |                   45 |

### 2.2 Splits

| Split                 |  Lines |            Writers |    Pages |
| :-------------------- | -----: | -----------------: | -------: |
| train (gold + public) | 12,613 | 36 gold + external | 363 gold |
| train_gold            |  1,606 |                 36 |      363 |
| val                   |    194 |                  6 |       53 |
| test                  |    217 |                  6 |       51 |

- Validation and test contain **gold lines only**, from writers that never appear in training (writer-independent).
- The gold set keeps only lines whose two independent transcriptions matched exactly.
- Data preparation drops empty or degenerate **training** images (h or w < 8 px, aspect > 60): 1 row removed. Validation and test are never filtered.

---

## 3. Fine-Tuning Method

### 3.1 Experiments

Only the fine-tuning data changes; architecture, tokenizer, recipe and decoding are identical.

| Run                         | Starting weights | Training data            | Max epochs / patience |
| :-------------------------- | :--------------- | :----------------------- | :-------------------- |
| `netra_zeroshot` (baseline) | published        | none                     | –                     |
| `netra_ft_gold`             | published        | train_gold (1,606 lines) | 20 / 5                |
| `netra_ft_all`              | published        | train (12,613 lines)     | 10 / 3                |

Epochs and patience are scaled to dataset size: one `ft_all` epoch is about 8× more updates than one `ft_gold` epoch.

### 3.2 Hyperparameters

| Setting              | Value                                                                              |
| :------------------- | :--------------------------------------------------------------------------------- |
| Fine-tuning          | Full: 19,198,597 / 19,198,597 parameters trainable                                 |
| Optimizer            | Adam (β 0.9, 0.999), no weight decay                                               |
| Learning rate        | 1e-4, 1 warm-up epoch, cosine decay to 1e-6                                        |
| Batch size           | 32                                                                                 |
| Loss                 | Cross-entropy, teacher forcing                                                     |
| Augmentation         | Netra built-in: pixelate 0.25, erode 0.25, blur 0.35, noise 0.35, shift 0.3        |
| Checkpoint selection | Lowest validation CER (NetraOCR's own scorer); test scored once                    |
| Hardware             | Kaggle, 1 × Tesla T4, fp32 (bf16 autocast disabled: T4 has compute capability 7.5) |
| Software             | Python 3.13, torch 2.11 (training); torch 2.16 (ONNX export)                       |
| Seeds                | ft_gold 3975241686, ft_all 70716453                                                |

Full settings: `artifacts/training/training_summary.json`.

---

## 4. Training Run

| Run             |      Epochs run | Best epoch | Best val CER (Netra scorer) | Train time | Peak GPU memory |
| :-------------- | --------------: | ---------: | --------------------------: | ---------: | --------------: |
| `netra_ft_gold` | 18 (early stop) |         13 |                      13.67% |   14.6 min |          4.6 GB |
| `netra_ft_all`  |      10 (limit) |          7 |                      12.60% |   35.8 min |          5.1 GB |

![Validation CER per epoch](artifacts/training/learning_curves.png)

- Both runs start from 52.82% validation CER (the published model) and halve it in the first epoch.
- `ft_all` has one unstable epoch (epoch 3: 23.99%) before settling.
- Per-epoch logs: `artifacts/training/training_log_ft_gold.csv`, `artifacts/training/training_log_ft_all.csv`.

---

## 5. Inference Protocol

- Engine: ONNX Runtime on a laptop CPU, greedy autoregressive decoding, one line at a time.
- The same machine and session for all three models, so speeds are comparable.
- ONNX and PyTorch outputs were checked to be identical on sampled validation and test lines.

```python
from netra_ocr.inference import Recognizer
rec = Recognizer("weights/netra_ft_all/recognition", device="cpu")
text = rec(PIL_image).text
```

---

## 6. Evaluation Methodology

Every model in the study is scored with **KHCWER** ([keosaly/KHCWER](https://github.com/keosaly/KHCWER), commit `17e44f0`) through the shared `shared.metrics` evaluator in the repository root; its normalization and scoring match the pinned KHCWER implementation.

### 6.1 Text normalization

`clean_and_normalize` is applied to both reference and prediction: `្ត` → `្ដ`, all whitespace removed, Khmer syllable reordering, Unicode NFC.

### 6.2 CER and WER

Per line, with the Levenshtein edit distance:

```
CER = Levenshtein(pred, gt) / max(len(pred), len(gt))
WER = Levenshtein(pred_words, gt_words) / max(#pred_words, #gt_words)    (words from khmercut)
```

Because the denominator is the longer string, KHCWER CER is capped at 100% and reads lower than the textbook CER.

### 6.3 Aggregation and statistics

- Split score = **mean over lines** (macro average), as in the rest of the team's results.
- Exact match = normalized prediction equals normalized reference.
- 95% confidence interval: bootstrap over lines (2,000 resamples).
- Model comparisons: paired bootstrap on per-line CER (5,000 resamples).
- Leakage check: CER on the 203 test lines whose sentence never occurs in training.

---

## 7. Results on the Held-Out Test Set

### 7.1 Main result table

217 test lines, 6 unseen writers.

| Model                 | Test CER % | 95% CI      | Test WER % |  Exact % | Val CER % | ms/line (CPU) | Rel. CER reduction |
| :-------------------- | ---------: | :---------- | ---------: | -------: | --------: | ------------: | -----------------: |
| Pretrained (baseline) |      45.78 | 42.35–49.15 |      71.40 |      2.3 |     46.38 |            63 |                  – |
| FT, gold only         |      13.71 | 11.59–15.83 |      29.27 |     30.9 |     12.79 |            66 |              70.1% |
| **FT, gold + public** |  **12.71** | 10.69–14.80 |  **27.12** | **34.6** | **10.63** |            68 |          **72.2%** |

### 7.2 Paired comparisons

| Comparison                | Δ CER (points) | 95% CI         |       p | Lines better / worse |
| :------------------------ | -------------: | :------------- | ------: | :------------------- |
| Baseline → gold only      |          −32.1 | −34.9 to −29.2 | < 0.001 | 202 / 6              |
| Baseline → gold + public  |          −33.1 | −35.9 to −30.2 | < 0.001 | 204 / 3              |
| Gold only → gold + public |           −1.0 | −2.5 to +0.6   |  ≈ 0.22 | 74 / 68              |

### 7.3 Breakdowns

| Model             | CER all % | CER unseen sentences % (203) | CER clear % (186) | CER partly unclear % (31) |
| :---------------- | --------: | ---------------------------: | ----------------: | ------------------------: |
| Baseline          |     45.78 |                        45.60 |             46.60 |                     40.83 |
| FT, gold only     |     13.71 |                        13.91 |             13.85 |                     12.89 |
| FT, gold + public |     12.71 |                        13.15 |             12.70 |                     12.79 |

### 7.4 Per-writer CER

| Writer | Baseline % | FT gold only % | FT gold + public % |
| :----- | ---------: | -------------: | -----------------: |
| W024   |       82.3 |           35.9 |               30.6 |
| W026   |       52.3 |           15.8 |               16.3 |
| W025   |       45.8 |           12.1 |               15.6 |
| W014   |       51.6 |           14.7 |               12.7 |
| W048   |       40.6 |           12.5 |               11.6 |
| W030   |       38.4 |           11.1 |                7.2 |

### 7.5 Cost

|                        |   Baseline |  FT gold only | FT gold + public |
| :--------------------- | ---------: | ------------: | ---------------: |
| Parameters (trainable) |  19.2M (–) | 19.2M (19.2M) |    19.2M (19.2M) |
| Training time (T4)     |          – |      14.6 min |         35.8 min |
| Peak GPU memory        |          – |        4.6 GB |           5.1 GB |
| Inference (CPU, ONNX)  | 63 ms/line |    66 ms/line |       68 ms/line |

---

## 8. Findings and Discussion

### Finding 1: A printed-text model adapts quickly to handwriting

Zero-shot, NetraOCR reaches 45.78% CER on handwriting against 0.96% on print. One epoch of fine-tuning already halves the validation error, and both runs converge within 7–13 epochs.

### Finding 2: In-domain data matters more than quantity

8× more training data gives 1.0 point less test CER, not significant. Most external lines are single words or short phrases, while the test set holds full sentences; the external sets also differ in style and label quality (e.g. 252 Thareah labels write `1,` where the page shows `1.`).

### Finding 3: Validation is optimistic for the larger run

`ft_all` reaches 10.63% validation CER against 12.79%, but the checkpoint is selected on that same 6-writer validation set, so part of the gap does not carry over to the test writers.

### Finding 4: Writer variation dominates

Per-writer CER of the best model ranges from 7.2% to 30.6%, far more than the 1-point gap between the two fine-tunes. W024 is hardest for every model.

### Finding 5: No leakage effect

14 test sentences also appear in training (different writers). CER on the 203 unseen sentences is within 0.5 point of the overall CER.

### Finding 6: Remaining errors

- **Fluent hallucination:** the decoder sometimes writes a plausible Khmer sentence that is not on the page (worst line, CER 0.83).
- **Short lines:** one wrong token on a very short line gives a large per-line CER (`នេះ។` read as `15។`, CER 0.75).
- **Vocabulary gaps:** `ឪ`, `ឫ`, `ឭ`, `៘`, `៎`, `•`, `…` are outside NetraOCR's vocabulary and are output as a space.

### Finding 7: No inference cost

The architecture is unchanged, so all three models run at 63–68 ms per line on a CPU.

### Limitations

- 217 test lines from 6 writers; wide confidence intervals (~4 points).
- The gold set keeps only lines both annotators agreed on, so test CER likely underestimates real-world error.
- One run per setting; seed-to-seed variation is not measured.
- Checkpoints selected with NetraOCR's scorer, not KHCWER.
- KHCWER CER is not directly comparable with textbook CER reported elsewhere.
- Not tested: freezing, LoRA, two-stage training, beam search; mixed Khmer–English text barely covered (2 test lines).

---

## 9. Conclusion

Full fine-tuning turns NetraOCR into a usable Khmer handwriting recognizer: test CER falls from 45.78% to 12.71% and a third of test lines are read perfectly, at no extra inference cost. The 1,606 gold lines carry almost all of the gain. The submitted model is **NetraOCR-FT, gold + public**; the gold-only model is a statistically equivalent alternative that trains in 15 minutes.

**Future work:** two-stage fine-tuning (public, then gold); more test writers; 3 seeds per setting; beam search and Netra's blockwise decoder; encoder-only or LoRA variants; adding the missing Khmer characters to the vocabulary.

---

## 10. Files in this folder

| File                                                                                    | Content                                                              |
| :-------------------------------------------------------------------------------------- | :------------------------------------------------------------------- |
| `artifacts/evaluation/predictions.csv`                                                                | `image_id, gt, prediction` for the 217 test lines (FT gold + public) |
| `artifacts/evaluation/prediction_cer_wer.csv`                                                         | + per-line `cer`, `wer` (KHCWER)                                     |
| `artifacts/evaluation/prediction_cer_wer_zeroshot.csv`, `artifacts/evaluation/prediction_cer_wer_ft_gold.csv` | Same, for the baseline and the gold-only model                |
| `artifacts/evaluation/results_comparison.md` / `.csv`                                                 | Three-model comparison table                                         |
| `artifacts/evaluation/metrics_<model>.json`                                                           | Overall, 95% CI, unseen-text, by script and by legibility            |
| `artifacts/training/training_log_ft_gold.csv`, `artifacts/training/training_log_ft_all.csv`             | Loss and validation CER per epoch                                    |
| `artifacts/training/training_summary.json`                                                            | Settings, versions, seeds, training time, peak GPU memory            |
| `artifacts/training/learning_curves.png`                                                              | Validation CER per epoch                                             |
| `shared/metrics.py`, `shared/khmer_norm.py` (repo root)                                 | Team's KHCWER scorer                                                 |

Re-score any predictions file:

```bash
python -m shared.metrics --help
```

## References

1. Netra-Lab. _A Squeeze-and-Excitation Transformer Network for Khmer Optical Character Recognition_ (paper in the Netra-OCR repository documentation).
2. Netra-Lab. Netra-OCR model (MIT), https://huggingface.co/Netra-Lab/Netra-OCR; code https://github.com/netra-ai-lab/Netra-OCR (commit `5170c7e`).
3. keosaly. KHCWER, https://github.com/keosaly/KHCWER (commit `17e44f0`).
4. LaySopanha/Khmer-Handwritten-Dataset; SoyVitou/khmer-handwritten-dataset-4.2k; Thareah/khmer-handwriting.
5. CADT Computer Vision class, khmer_hw_ocr_v1.0_gold (internal, double-annotated).
