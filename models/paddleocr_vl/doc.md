# PaddleOCR-VL Test Evaluation Report

- **Generated (UTC):** 2026-12-21 05:11:14
- **Model adapter:** `LeangChhay/paddleOCR_VL_khmer_handwritting`
- **Dataset:** `/home/ltu_team/workspace/leangchhay/ocr/fine_tuning/paddle_ocr/data/inference/dataset/test.jsonl`
- **Evaluated images:** 217
- **Inference during this run:** Skipped; all predictions were already cached

## Executive summary

The saved predictions score **11.33% mean CER** and **32.06% mean WER** across 217 test images. 52 predictions (23.96%) exactly match their references after the configured Khmer text normalization. The CER median is 8.33%; the higher mean indicates that some examples have substantially larger character error than a typical example.

## Results

| Metric       |          Result | Description                                                   |
| ------------ | --------------: | ------------------------------------------------------------- |
| Mean CER     |        11.3349% | Macro-average character error across images                   |
| Median CER   |         8.3333% | Middle per-image CER after sorting                            |
| Mean WER     |        32.0584% | Macro-average word error across images                        |
| Median WER   |        30.0000% | Middle per-image WER after sorting                            |
| Exact match  | 23.96% (52/217) | Normalized prediction exactly matches normalized ground truth |
| Total images |             217 | Test records with predictions                                 |

### CER distribution

| Per-image CER range   | Images |  Share |
| --------------------- | -----: | -----: |
| Exact match (CER = 0) |     52 | 23.96% |
| 0 < CER <= 0.10       |     76 | 35.02% |
| 0.10 < CER <= 0.20    |     51 | 23.50% |
| 0.20 < CER <= 0.50    |     36 | 16.59% |
| CER > 0.50            |      2 |  0.92% |

Quartiles (inclusive method): Q1 = 0.0208, median = 0.0833, Q3 = 0.1538. Minimum CER = 0.0000; maximum CER = 1.0000. Minimum WER = 0.0000; maximum WER = 1.0000.

## Metrics and calculation

For each image, the ground-truth string and OCR prediction are scored as a pair. The helper implementation is `util/find_cer_wer.py`; text cleanup is performed by `util/khmer_norm.py`.

### Text normalization

Before comparison, `clean_and_normalize` applies the following operations in order:

1. Replaces the Khmer sequence `្ត` with `្ដ`.
2. Removes whitespace, tabs, and zero-width characters (U+200B, U+200C, U+200D).
3. Reorders Khmer syllable components using the repository's `KhmerSyllableReorder` implementation.
4. Applies Unicode NFC normalization.

Consequently, whitespace differences and differences corrected by this normalizer do not contribute to CER or WER. This measures text similarity after normalization, not strict byte-for-byte or visual-layout similarity. The normalizer's specific `្ត`-to-`្ដ` substitution also means those forms are treated as equivalent after cleanup.

### Levenshtein edit distance

Both metrics use the same dynamic-programming edit-distance algorithm. For sequences `a` and `b`, let `D[i, j]` be the minimum edits needed to transform the first `i` elements of `a` into the first `j` elements of `b`:

```text
D[i, 0] = i                         (delete i elements)
D[0, j] = j                         (insert j elements)
D[i, j] = min(
    D[i-1, j] + 1,                  deletion
    D[i, j-1] + 1,                  insertion
    D[i-1, j-1] + (a[i] != b[j])    match or substitution
)
edit_distance(a, b) = D[len(a), len(b)]
```

The distance is a count of the minimum insertions, deletions, and substitutions. A match costs zero; each insertion, deletion, or substitution costs one. Transpositions are not a single special operation: reordering elements is represented as the edits needed by this recurrence.

### Character Error Rate (CER)

CER compares the normalized strings directly, character by character. Python string elements are used; Khmer grapheme clusters are not separately segmented. The implementation uses the larger of the two string lengths as the denominator:

```text
CER = character_edit_distance(reference, prediction) / max(len(reference), len(prediction))
```

A score of `0` means the normalized strings are identical. A score of `1` means the edit distance is as large as the longer string under this denominator. This max-length denominator bounds the score between 0 and 1, including when the prediction is longer than the reference. If both strings are empty, the helper's equality check returns zero before division.

Illustrative example: reference `ABC` and prediction `ADC` need one substitution. Their CER is `1 / max(3, 3) = 0.3333`.

### Word Error Rate (WER)

WER first normalizes each string, then splits it into Khmer word tokens using `khmercut.tokenize`. Levenshtein distance is calculated over those token sequences, not over characters:

```text
WER = word_edit_distance(reference_tokens, prediction_tokens) / max(len(reference_tokens), len(prediction_tokens))
```

A token substitution, insertion, or deletion each costs one edit. Tokenization affects WER: a different segmentation can change the token sequence and therefore the score even when the strings look similar. As with CER, a score of zero means the normalized token sequences are identical. If the reference tokens are `[a, b, c]` and the prediction tokens are `[a, x, c]`, the word distance is one, so WER is `1 / max(3, 3) = 0.3333`.

### Dataset-level aggregation and exact match

The reported mean CER and mean WER are macro-averages: calculate each image's score first, then take the arithmetic mean across images. Thus, every image has equal weight; a short line counts as much as a long line. These values are not computed by concatenating all references and predictions into one corpus-level sequence. The exact-match count is the number of images whose normalized CER is exactly zero; its percentage is `exact_matches / total_images * 100`.

**Metric convention:** many OCR publications define CER as `edit_distance / reference_length`, and commonly define WER using reference word count as the denominator. This project instead divides each distance by the **maximum** of reference and prediction lengths. If only one sequence is empty, the non-empty sequence gives a nonzero denominator; if both are empty, the equality shortcut returns zero. The max-length denominator caps scores at 1, but means these results should be compared only with other evaluations using the same normalization, tokenizer, denominator, and aggregation method.

## Evaluation procedure

1. Read each JSONL record, resolve its image path relative to the dataset file, and extract the assistant message as ground truth.
2. Read `image_id` and `prediction` from the predictions CSV. Predictions are keyed by image ID; existing valid IDs are reused, and inference runs only for test IDs that are missing. Extra IDs not present in the current test split are ignored.
3. When inference is needed, load the adapter from the configured Hugging Face model ID and the processor from the PaddleOCR-VL base model. The default generation cap is 512 new tokens; the script configures `use_cache=False`, `temperature=1.5`, and `min_p=0.1`. It slices off prompt tokens and decodes generated tokens with `skip_special_tokens=True`.
4. Save/refresh the predictions CSV, calculate each image's CER and WER, print the aggregate summary, save the per-image metrics CSV, and generate the CER heatmap from highest to lowest CER.

### Interpretation and limitations

- CER focuses on character-level transcription differences; WER is more sensitive to Khmer token boundaries.
- The reported means give equal weight to all images and use the project-specific max-length denominator described above.
- Text normalization deliberately removes whitespace and applies Khmer-specific rewrites, so spacing and line breaks are not scored. Punctuation characters affect edit distance, but the metrics do not assess visual punctuation placement or alignment.
- The exact-match rate is stricter than a low average error rate: any remaining normalized character difference makes an image a non-exact match.
- If a complete predictions CSV already exists, evaluation reuses it and does not reload or run the model. The predictions CSV does not record generation settings or model revision, so those details cannot be independently established for cached predictions.

## Observations from this run

- The mean CER (11.33%) is above the median (8.33%), indicating that high-error examples pull the average upward.
- 2 of 217 images (0.92%) have CER greater than 0.50; these are high-priority cases for manual inspection.
- The best CER is 0.0000; the worst is 1.0000.

## Highest-CER examples

| Image ID    |    CER |    WER |
| ----------- | -----: | -----: |
| P-DFBMX6_06 | 1.0000 | 1.0000 |
| P-YMCDP8_17 | 0.9246 | 0.9853 |
| P-FFPH5H_12 | 0.4722 | 0.9000 |
| P-TUUBLB_01 | 0.4444 | 1.0000 |
| P-PJY38G_14 | 0.4130 | 0.6667 |
| P-FFPH5H_10 | 0.4118 | 0.6667 |
| P-WL9UQ4_13 | 0.3704 | 0.8462 |
| P-JN2W42_12 | 0.3611 | 0.5455 |
| P-N5FRXL_14 | 0.3542 | 0.8462 |
| P-G6PS5L_03 | 0.3478 | 0.8889 |

## Output files

- Predictions: `test_predictions.csv`
- Per-image metrics: `test_predictions_metrics.csv`
- CER heatmap: `test_cer_heatmap.png`
- This report: `test_evaluation_report.md`
