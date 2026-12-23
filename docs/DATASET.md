# Khmer Handwritten OCR Dataset

> **Dataset availability:** This dataset is **private**. It is **not being released** publicly and is **hidden** (stored locally and excluded from Git).

## Dataset Totals

The dataset contains **13,025** handwritten text lines across the CV Course data and the three external datasets.

| Source                                  |      Train |     Val |    Test |      Total |
| --------------------------------------- | ---------: | ------: | ------: | ---------: |
| CV Course (`khmer_hw_ocr_v1.0_gold`)    |      1,606 |     194 |     217 |      2,017 |
| Thareah/khmer-handwriting               |      2,891 |       0 |       0 |      2,891 |
| SoyVitou/khmer-handwritten-dataset-4.2k |      4,202 |       0 |       0 |      4,202 |
| LaySopanha/Khmer-Handwritten-Dataset    |      3,915 |       0 |       0 |      3,915 |
| **Grand total**                         | **12,614** | **194** | **217** | **13,025** |

The main dataset comes from the CV Course (2,017 lines); the three external datasets contribute 11,008 training lines in total.

<!--
Legacy dataset contract and implementation details:

## Location and resolution

Default local location:

```text
data/khmer_handwritten_ocr_dataset/
├── train.csv
├── val.csv
├── test.csv
├── train.jsonl
├── val.jsonl
├── test.jsonl
├── README.md
└── images/
    ├── train/
    ├── val/
    └── test/
```

`shared.dataset.resolve_dataset_root()` resolves in this order:

1. Explicit `root` argument
2. Environment variable `KHMER_OCR_DATASET_DIR`
3. `<repo>/data/khmer_handwritten_ocr_dataset`

Nothing in `shared.dataset` reads the dataset at import time. Missing files raise only when `load_split`, `resolve_image`, `validate_layout`, or `fingerprint` is called. Single-image inference must not require the dataset.

For a different machine or Kaggle:

```bash
export KHMER_OCR_DATASET_DIR=/path/to/khmer_handwritten_ocr_dataset
```

If using `shared` from notebooks outside the repo root, either install the repo as a package (`pip install -e .` from the repo root) or add the repo root to `sys.path`.

## Shared API

```python
from shared.dataset import (
    load_split,
    resolve_dataset_root,
    resolve_image,
    split_paths,
    validate_layout,
    fingerprint,
)

root = resolve_dataset_root()
train_rows = load_split("train")                  # CSV: image/text/source
test_rows = load_split("test", format="jsonl")     # JSONL normalized to same keys
image_path = resolve_image(test_rows[0], "test")   # absolute Path
counts = validate_layout()                         # checks files, counts, images
test_fp = fingerprint("test")                      # canonical CSV SHA-256
```

- `load_split` returns dicts with `image`, `text`, `source` for both formats. JSONL has no `source` field, so `source` is `""`.
- `split_paths("test")` returns `{"csv": …, "jsonl": …, "images": …}`.
- `validate_layout()` defaults to expected counts (train 12,614 / val 194 / test 217), checks CSV columns, checks CSV/JSONL count and image-set agreement, and checks every image exists. Pass `expected_counts=None` for synthetic fixtures or other snapshots.
- `fingerprint(split)` is the SHA-256 of sorted `[image, text, source]` rows serialized as compact UTF-8 JSON (`ensure_ascii=False`, separators `,` `:`), matching the convention already used in model provenance records.

### Verified fingerprints (current dataset)

| Split |  Rows | Canonical SHA-256                                                  |
| ----- | ----: | ------------------------------------------------------------------ |
| train | 12614 | `dbcb337eceea5439b17fdbdef687b0e1da0bb3659f99b751f2f4b58b36b8095c` |
| val   |   194 | `cf8fa03d541a34cb58fd3a67f7559d7740444d916042f50a352454ae652dcdc2` |
| test  |   217 | `ef7c8d19eb3c6f3d2af7c93a3c55cb4af3a5e17e5f7a4bb50e15cd208c6ec04f` |

## Annotation format

### CSV

`train.csv`, `val.csv`, and `test.csv` contain the same columns:

| Column   | Description                                                                                                                                          |
| -------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| `image`  | Path to the image, relative to the dataset root (e.g. `images/train/xxx.png`).                                                                       |
| `text`   | Normalised transcription.                                                                                                                            |
| `source` | Origin of the sample. External datasets with native splits use `<owner>/<dataset>/<original_split>`. The internal set uses `khmer_hw_ocr_v1.0_gold`. |

### JSONL

`train.jsonl`, `val.jsonl`, and `test.jsonl` contain one object per line in the VLM message format:

```json
{
  "images": ["images/test/P-3282VT_03.png"],
  "messages": [
    {
      "role": "user",
      "content": [
        { "type": "text", "text": "OCR:" },
        { "type": "image", "image": "images/test/P-3282VT_03.png" }
      ]
    },
    { "role": "assistant", "content": [{ "type": "text", "text": "…" }] }
  ]
}
```

- `images[0]` is the image path relative to the dataset root.
- The first `assistant` message text is the ground-truth transcription.
- JSONL has no `source` column.

> **Note on splits:** the `/split` suffix in the `source` column only records the original split inside the source dataset. It does **not** define the split of this dataset. The split is determined solely by the annotation file name: rows in `train.csv` belong to `train`, rows in `val.csv` belong to `val`, and rows in `test.csv` belong to `test`.

## Final splits

Generated automatically by `data_gather.py`. The `val` and `test` splits contain only the internal gold data and are unchanged in membership; every external dataset is merged into `train`.

| Split     |   Samples |
| :-------- | --------: |
| train     |     12614 |
| val       |       194 |
| test      |       217 |
| **total** | **13025** |

## Normalisation

Every label is normalised before being written:

1. Converted to **Unicode NFC** (`unicodedata.normalize("NFC", text)`).
2. All **zero-width spaces (U+200B)** are removed.
3. The full **khmernormalizer** pipeline was applied (`normalize(text, unicode_norm="NFC", remove_zwsp=True)`), which also cleans quotes, duplicate punctuation/coeng, repeated trailing vowels, duplicate whitespace, and reorders Khmer characters.

Evaluation normalization is implemented in `shared/khmer_norm.py`.

## Sources and provenance

| Source                                                                                                             | Detail                                                                                                                                                                                                  | Samples added | Added to         |
| ------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------: | ---------------- |
| `khmer_hw_ocr_v1.0_gold`                                                                                           | Internal gold set. Line-level handwritten text from CADT Computer Vision students' notebooks, transcribed independently by two students; only lines where both transcriptions matched exactly are kept. |          2017 | test, train, val |
| [Thareah/khmer-handwriting](https://huggingface.co/datasets/Thareah/khmer-handwriting)                             | Public Khmer handwriting dataset from HuggingFace. All of its native splits (train/validation/test) are merged into the final train set.                                                                |          2891 | train            |
| [SoyVitou/khmer-handwritten-dataset-4.2k](https://huggingface.co/datasets/SoyVitou/khmer-handwritten-dataset-4.2k) | Public 4.2k Khmer handwritten dataset from HuggingFace. Every available split is merged into the final train set.                                                                                       |          4202 | train            |
| [LaySopanha/Khmer-Handwritten-Dataset](https://github.com/LaySopanha/Khmer-Handwritten-Dataset)                    | Curated Khmer handwritten crops (high-school lessons, homework, exams) from the CADT capstone project. The dataset has no predefined split, so all samples were added to the final train set.           |          3915 | train            |

### Per-source original split breakdown

#### `khmer_hw_ocr_v1.0_gold`

- Internal gold set. Line-level handwritten text from CADT Computer Vision students' notebooks, transcribed independently by two students; only lines where both transcriptions matched exactly are kept.
- Location: `local: khmer_hw_ocr_v1.0_gold/`

| Original split | Added to |  Samples |
| :------------- | :------- | -------: |
| train          | train    |     1606 |
| val            | val      |      194 |
| test           | test     |      217 |
| **subtotal**   |          | **2017** |

#### [Thareah/khmer-handwriting](https://huggingface.co/datasets/Thareah/khmer-handwriting)

- Public Khmer handwriting dataset from HuggingFace. All of its native splits (train/validation/test) are merged into the final train set.

| Original split | Added to |  Samples |
| :------------- | :------- | -------: |
| train          | train    |     2311 |
| validation     | train    |      291 |
| test           | train    |      289 |
| **subtotal**   |          | **2891** |

#### [SoyVitou/khmer-handwritten-dataset-4.2k](https://huggingface.co/datasets/SoyVitou/khmer-handwritten-dataset-4.2k)

- Public 4.2k Khmer handwritten dataset from HuggingFace. Every available split is merged into the final train set.

| Original split | Added to |  Samples |
| :------------- | :------- | -------: |
| train          | train    |     4202 |
| **subtotal**   |          | **4202** |

#### [LaySopanha/Khmer-Handwritten-Dataset](https://github.com/LaySopanha/Khmer-Handwritten-Dataset)

- Curated Khmer handwritten crops (high-school lessons, homework, exams) from the CADT capstone project. The dataset has no predefined split, so all samples were added to the final train set.

| Original split | Added to |  Samples |
| :------------- | :------- | -------: |
| (none)         | train    |     3915 |
| **subtotal**   |          | **3915** |

The same provenance text was previously recorded in `models/crnn_ctc/dataset_provenance.md` and the ignored local `data/khmer_handwritten_ocr_dataset/README.md`.
-->
