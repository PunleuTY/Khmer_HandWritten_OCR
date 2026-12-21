# Khmer Handwritten OCR Dataset

Generated automatically by `data_gather.py`. The `val` and `test` splits contain only the internal gold data and are unchanged in membership; every external dataset is merged into `train`.

## Final splits

| Split     |   Samples |
| :-------- | --------: |
| train     |     12614 |
| val       |       194 |
| test      |       217 |
| **total** | **13025** |

## Annotation format

Each of `train.csv`, `val.csv`, and `test.csv` contains the same columns:

| Column   | Description                                                                                                                                               |
| :------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `image`  | Path to the image, relative to the CSV file (e.g. `images/train/xxx.png`).                                                                                |
| `text`   | Normalised transcription (see below).                                                                                                                     |
| `source` | Origin of the sample. External datasets with native splits use `<owner>/<dataset>/<original_split>`. The internal set uses just `khmer_hw_ocr_v1.0_gold`. |

> **Note on splits:** the `/split` suffix in the `source` column only records the _original_ split inside the source dataset. It does **not** define the split of this new dataset. The split of this new dataset is determined solely by the annotation file name: rows in `train.csv` belong to `train`, rows in `val.csv` belong to `val`, and rows in `test.csv` belong to `test`.

## Normalisation

Every label is normalised before being written:

1. Converted to **Unicode NFC** (`unicodedata.normalize("NFC", text)`).
2. All **zero-width spaces (U+200B)** are removed.
3. The full **khmernormalizer** pipeline was applied (`normalize(text, unicode_norm="NFC", remove_zwsp=True)`), which also cleans quotes, duplicate punctuation/coeng, repeated trailing vowels, duplicate whitespace, and reorders Khmer characters.

## Sources

| Source                                                                                                             | Detail                                                                                                                                                                                                  | Samples added | Added to         |
| :----------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------: | :--------------- |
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
