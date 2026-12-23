# Fine-Tuning PaddleOCR-VL with LoRA for Khmer Handwritten Line OCR

**Technical Report (paper-ready methods, results, and analysis)**

- **Task:** Khmer handwritten text-line recognition (image-to-text OCR)
- **Base model:** `unsloth/PaddleOCR-VL` (PaddleOCR-VL-0.9B, 973,778,752 parameters)
- **Fine-tuned adapter:** `LeangChhay/paddleOCR_VL_khmer_handwritting` (LoRA, 15,190,016 trainable parameters, 1.56%)
- **Training environment:** Kaggle, 1x Tesla T4 (14.562 GB), 16-bit LoRA, Unsloth + TRL `SFTTrainer`
- **Dataset:** `data/khmer_handwritten_ocr_dataset` (13,025 line images; train 12,614 / val 194 / test 217)
- **Held-out test set:** 217 line images from 51 pages and 6 writers (writer-independent gold split)
- **Test result:** **11.33% mean CER**, **8.33% median CER**, **32.06% mean WER**, **23.96% (52/217) exact match**
- **Primary artifacts:** `train/train_khmer-handwritten-ocr.ipynb`, `inference.py`, repo-level `shared/metrics.py` and `shared/khmer_norm.py`, `artifacts/evaluation/predictions.csv`, `artifacts/evaluation/prediction_cer_wer.csv`, `artifacts/evaluation/test_cer_heatmap.png`, `doc.md`, `artifacts/evaluation/test_evaluation_results.html`

---

## 0. Executive Summary

We fine-tuned PaddleOCR-VL-0.9B, a compact vision-language document OCR model, for Khmer handwritten text-line recognition using parameter-efficient LoRA adapters. Training used 12,614 line images drawn from the internal double-annotated gold set and three public Khmer handwriting datasets, while validation (194 lines) and test (217 lines) came only from the internal gold set and were split by writer. The model was trained for 2 epochs (1,578 optimizer steps, effective batch size 16) on a single Tesla T4, taking 3 h 43 min and peaking at 5.85 GB allocated GPU memory. Only 1.56% of the model's 973.8M parameters were trainable.

On the held-out 217-line test set, the fine-tuned model reached **11.33% mean CER** (median 8.33%, Q1 2.08%, Q3 15.38%) and **32.06% mean WER** (median 30.00%). **52 lines (23.96%) were exact matches** after Khmer normalization; **59.0%** had CER <= 0.10 and **82.5%** had CER <= 0.20. Only **2 of 217 images (0.92%)** exceeded CER 0.50, and **exactly one image reached CER = 1.0** (`P-DFBMX6_06`, a 4-character line `នេះ។` misread as `158`). The second-worst case (CER 0.9246) was a degenerate generation loop that repeated `សិស្ស` 59 times. These two cases, together with the gap between mean and median CER, show that the aggregate average is pulled upward by a small number of failure modes rather than by uniformly high error. The results support the viability of LoRA-adapting a 0.9B document VLM for low-resource handwritten Khmer OCR under modest compute, while also exposing reproducibility and evaluation caveats that should be addressed in a publication (stochastic cached decoding, prompt-order mismatch in `inference.py`, macro-only max-length-normalized metrics, and a small 6-writer test set).

---

## 1. Model

### 1.1 Base model

The base checkpoint is `unsloth/PaddleOCR-VL`, an Unsloth-packaged version of **PaddleOCR-VL-0.9B** (Cui et al., 2025, arXiv:2510.14528). PaddleOCR-VL is an ultra-compact vision-language model for document parsing that combines:

- a **NaViT-style dynamic-resolution visual encoder** (the processor dynamically resizes inputs; training logs show `smart_resize` adjusting heights to multiples of 28), and
- the **ERNIE-4.5-0.3B** language model as the decoder.

The official model supports 109 languages and element-level tasks such as OCR, table, formula, and chart recognition. For this project, the model is used only for the element-level OCR task: the user prompt is the string `OCR:` followed by the image, and the assistant response is the Khmer transcription of the cropped text line.

At load time the model has **973,778,752 parameters**. It was loaded in 16-bit precision (no 4-bit or 8-bit quantization; the training log states "Switching to 16bit LoRA") with `trust_remote_code=True` and `attn_implementation` supplied through Unsloth's `FastVisionModel`.

### 1.2 Fine-tuned artifact

The resulting LoRA adapter and processor were saved and published as:

- `LeangChhay/paddleOCR_VL_khmer_handwritting`

---

## 2. Dataset

### 2.1 Full dataset composition

The dataset directory is `data/khmer_handwritten_ocr_dataset`. Every label is a line-level crop plus a UTF-8 transcription. The final splits are:

| Split     |    Samples |
| :-------- | ---------: |
| train     |     12,614 |
| val       |        194 |
| test      |        217 |
| **Total** | **13,025** |

The internal gold set (`khmer_hw_ocr_v1.0_gold`) is split by writer: no writer appears in more than one split. For the gold test split specifically, there are **217 line images from 51 pages and 6 writers**. Each page was transcribed independently by two students and the gold release keeps only lines where both transcriptions matched exactly, so the gold labels are double-checked and have minimal transcription noise.

### 2.2 Training-set sources

The validation and test splits contain only the internal gold data. All external datasets are merged into `train`:

| Source                                                   | Added to train | Notes                                           |
| :------------------------------------------------------- | -------------: | :---------------------------------------------- |
| `khmer_hw_ocr_v1.0_gold` (internal, train subset)        |          1,606 | CADT CV students' notebooks, double-transcribed |
| `Thareah/khmer-handwriting` (HF, all splits)             |          2,891 | native train/val/test merged into train         |
| `SoyVitou/khmer-handwritten-dataset-4.2k` (HF)           |          4,202 | all splits merged into train                    |
| `LaySopanha/Khmer-Handwritten-Dataset` (GitHub/capstone) |          3,915 | curated crops from lessons, homework, exams     |
| **Train total**                                          |     **12,614** |                                                 |

Test-set source distribution: 217/217 rows are `khmer_hw_ocr_v1.0_gold`, i.e. the test set measures in-domain generalization to unseen writers' notebook handwriting, not transfer to the external distributions.

### 2.3 Label normalization

Dataset labels were normalized before release with Unicode NFC, removal of zero-width spaces (U+200B), and the `khmernormalizer` pipeline (`normalize(text, unicode_norm="NFC", remove_zwsp=True)`). Label cleanup includes quote/punctuation cleanup, duplicate punctuation/coeng cleanup, repeated trailing-vowel cleanup, duplicate-whitespace cleanup, and Khmer character reordering. The evaluation performs a separate normalization pass (Section 6.1) before scoring.

### 2.4 JSONL format and instruction

`prepare_dataset.py` (and the notebook fallback in cell 9) converts each CSV row to a JSONL record containing image paths, not pixels, so images can be lazy-loaded by the DataLoader:

```json
{
  "images": ["images/train/P-22VWA7_01.png"],
  "messages": [
    {
      "role": "user",
      "content": [
        { "type": "text", "text": "OCR:" },
        { "type": "image", "image": "images/train/P-22VWA7_01.png" }
      ]
    },
    {
      "role": "assistant",
      "content": [{ "type": "text", "text": "សកម្មភាពពាណិជ្ជកម្មយ៉ាងមមាញឹក" }]
    }
  ]
}
```

The instruction string is `OCR:` for every sample. The training time ordering of user content is **text first, then image**.

---

## 3. Fine-Tuning Method (LoRA)

Fine-tuning used Unsloth's `FastVisionModel` and TRL's `SFTTrainer` with LoRA adapters (not full fine-tuning).

### 3.1 LoRA configuration

From notebook cell 12 (`FastVisionModel.get_peft_model`):

| Hyperparameter             | Value                                                                                                                         |
| :------------------------- | :---------------------------------------------------------------------------------------------------------------------------- |
| Rank `r`                   | 16                                                                                                                            |
| `lora_alpha`               | 32                                                                                                                            |
| LoRA scaling (`alpha / r`) | 2.0 (standard LoRA; `use_rslora=False`)                                                                                       |
| `lora_dropout`             | 0.05                                                                                                                          |
| `bias`                     | `none`                                                                                                                        |
| Random seed                | 3407                                                                                                                          |
| Gradient checkpointing     | `"unsloth"`                                                                                                                   |
| Target modules             | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`, `out_proj`, `fc1`, `fc2`, `linear_1`, `linear_2` |
| Trainable parameters       | **15,190,016 / 973,778,752 (1.56%)**                                                                                          |

The target list covers both the attention/MLP projections of the language decoder and the vision-side projection/linear layers, allowing the adapter to adapt both visual feature extraction and decoding.

### 3.2 Collator and response-only training

The notebook builds an `UnslothVisionDataCollator` with:

- `max_seq_length = 2048`
- `ignore_index = -100`
- `train_on_responses_only = True` (confirmed by the output "Response-only masking enabled."), so loss is computed only on the assistant transcription, not on the image/instruction tokens
- instruction/response markers detected from the processor chat template, with a fallback to full-sequence training if detection fails
- `pad_to_multiple_of = 8`
- `resize = "max"`, letting the PaddleOCR-VL processor choose the dynamic resolution

Images are loaded lazily: a `datasets` transform opens each image file at sample fetch time and converts it to RGB, so only the active batch is held in RAM.

---

## 4. Training Configuration and Run

### 4.1 Hyperparameters

From notebook cells 5, 11, 16, and 18:

| Setting                           | Value                           |
| :-------------------------------- | :------------------------------ |
| Base model                        | `unsloth/PaddleOCR-VL`          |
| Precision                         | 16-bit LoRA (no quantization)   |
| Max sequence length               | 2048                            |
| Epochs                            | 2                               |
| Per-device train batch size       | 2                               |
| Gradient accumulation steps       | 8                               |
| Effective batch size              | 16                              |
| Optimizer                         | `adamw_8bit`                    |
| Learning rate                     | 2e-4                            |
| LR schedule                       | linear, warmup ratio 0.03       |
| Weight decay                      | 0.001                           |
| Logging steps                     | 10                              |
| Evaluation strategy               | `steps`, every 200 steps        |
| Per-device eval batch size        | 4                               |
| Save strategy                     | per epoch                       |
| Seed                              | 3407                            |
| Dataloader workers                | 2                               |
| Packing / padding-free            | False / False                   |
| Mixed precision                   | fp16 (T4 does not support bf16) |
| Max generation tokens (inference) | 512                             |

Software stack pinned by the notebook: `unsloth==2026.11.3`, `unsloth_zoo==2026.11.4`, `transformers==4.56.2`, `trl==1.15.0`, `datasets==4.8.5`, `peft==0.21.2`, `accelerate==1.15.0`, `bitsandbytes==0.50.2`, `tokenizers==0.22.2`, `sentencepiece==0.2.2`, `protobuf==7.36.2`, `hf_transfer==0.1.9`.

### 4.2 Observed training run

The logged run used one of the two visible T4 GPUs and produced:

| Quantity                                | Value                                            |
| :-------------------------------------- | :----------------------------------------------- |
| Training start (log)                    | 2026-12-10 04:05:43                              |
| Training finish (log)                   | 2026-12-10 07:48:48                              |
| Training duration                       | 13,384.91 s (**3 h 43 min 04 s**)                |
| Examples / epochs                       | 12,614 / 2                                       |
| Total optimizer steps                   | **1,578**                                        |
| Effective batch size                    | 16                                               |
| GPU                                     | Tesla T4, 14.562 GB total                        |
| Peak allocated GPU memory               | **5.85 GB**                                      |
| Peak reserved GPU memory                | **6.75 GB**                                      |
| Final validation pass                   | `eval_loss = 0.9856`, runtime 33.67 s            |
| Validation evaluations logged           | 8 points (every 200 steps plus final evaluation) |
| Best logged validation loss             | 0.9856 (the final evaluation)                    |
| Training loss (Trainer summary average) | **1.1727**                                       |
| Last logged training batch losses       | 0.3598-0.3796 (steps 1550-1570)                  |
| Training throughput                     | 1.885 samples/s, 0.118 steps/s                   |
| Evaluation throughput                   | 5.76 samples/s (~33.5 s per 194-example pass)    |
| Total training FLOPs                    | 3.655e16                                         |

The Trainer's reported `train_loss = 1.1727` is the running average across training steps (including the high-loss warm-up/early phase), not the final-step loss; by the end of training the logged batch losses are around 0.36-0.38.

The notebook also writes `artifacts/training/training_log.csv` and `artifacts/training/training_summary.json`; both are now included in this directory. The `learning_curves.png` plot itself remains at the Kaggle output path (`/kaggle/working/khmer_paddleocr_output/learning_curves.png`) and can be regenerated from `artifacts/training/training_log.csv`.

**Training caveat from the log:** `PaddleOCRVLForConditionalGeneration` does not accept `num_items_in_batch`, so gradient accumulation is "very slightly less accurate" per the Unsloth warning. This is a minor approximation, not a failure.

### 4.3 Training dynamics (`artifacts/training/training_log.csv` / `artifacts/training/training_summary.json`)

The training log contains 157 training-loss rows (every 10 steps), 8 validation-loss rows, and the final summary row. Validation loss decreased monotonically at every evaluation:

| Step | Epoch | Validation loss |
| ---: | ----: | --------------: |
|  200 | 0.254 |          3.3534 |
|  400 | 0.507 |          2.1138 |
|  600 | 0.761 |          1.6407 |
|  800 | 1.014 |          1.3176 |
| 1000 | 1.268 |          1.2219 |
| 1200 | 1.521 |          1.1392 |
| 1400 | 1.775 |          1.0417 |
| 1578 | 2.000 |          0.9856 |

Additional observations:

- **Training loss:** the first logged batch loss at step 10 was 6.2412; 100-step-window averages fell to ~2.78 around step 200, ~0.78 around step 600, ~0.40 around step 1200, and ~0.37 at the end. The run was still improving when it stopped, with no validation overfitting observed within 2 epochs.
- **Learning-rate schedule:** linear warm-up reached the peak 2e-4 around step 50 (3% of 1,578 steps ~ 47 steps), followed by linear decay to ~1.44e-6 at step 1570.
- **Gradient norm:** excluding one non-finite log entry, the median logged gradient norm was 4.27 (range 1.86-9.92), with no gradient-explosion pattern. A single `grad_norm = nan` is logged at step 230 while its loss (2.3559) and all subsequent losses/gradient norms remain finite and improve; this looks like a transient/logging anomaly rather than divergence, but it is worth noting in a reproducibility audit.
- **Throughput:** training processed 1.885 samples/s (0.118 optimizer steps/s); each 194-example validation pass took ~33.5 s (5.76 samples/s).

---

## 5. Inference Protocol

The test predictions were generated with the fine-tuned adapter and cached to a CSV. The evaluation report (`doc.md`) states that inference was skipped during the report run because all predictions were already cached.

The repository inference script (`inference.py`) implements:

1. Load adapter `LeangChhay/paddleOCR_VL_khmer_handwritting` with `FastVisionModel.from_pretrained(..., load_in_4bit=False, trust_remote_code=True, attn_implementation="eager")`; call `FastVisionModel.for_inference`.
2. Load processor from the base model `unsloth/PaddleOCR-VL` with `AutoProcessor.from_pretrained(..., trust_remote_code=True)`.
3. Open the image and convert to RGB.
4. Build a chat message with a user turn containing an image and the text `OCR:`.
5. Tokenize with `apply_chat_template(..., add_generation_prompt=True)`.
6. Generate with:
   - `max_new_tokens = 512`
   - `use_cache = False`
   - `temperature = 1.5`
   - `min_p = 0.1`
7. Strip prompt tokens, decode with `skip_special_tokens=True`, and trim whitespace.

**Important reproducibility caveat:** `temperature=1.5` and `min_p=0.1` enable stochastic sampling (the script does not force greedy decoding or set a seed). Sampling with `use_cache=False` also makes the evaluation slower and non-deterministic. This likely explains the degenerate repetition loop observed on one test image (`P-YMCDP8_17`, Section 8). In addition, the prediction CSV does not record model revision, generation parameters, or sampling seed, so the cached predictions cannot be independently reproduced from the artifacts alone.

---

## 6. Evaluation Methodology

The evaluation helper is implemented in the shared evaluator `shared/metrics.py` and `shared/khmer_norm.py` (repo root). The report in `doc.md` is generated from the cached predictions (`artifacts/evaluation/predictions.csv`) and the test JSONL references.

### 6.1 Text normalization

For both reference and prediction, `clean_and_normalize` applies, in order:

1. Replace the Khmer sequence `្ត` with `្ដ`.
2. Remove all whitespace (spaces, tabs) and zero-width characters U+200B, U+200C, U+200D.
3. Reorder Khmer syllable components with `KhmerSyllableReorder` (base consonant, register shifters, robat, coeng/subscripts, dependent vowels, non-spacing diacritics, spacing diacritics), including canonical vowel rewrites such as `េ + ី -> ើ` and `េ + ា -> ោ`.
4. Apply Unicode NFC normalization.

Consequences:

- Spacing differences do not count as errors. Indeed, 6 test lines differ from their reference only in whitespace, and normalization turns them into exact matches (46 raw exact matches vs 52 normalized exact matches; +13.0% relative).
- The `្ត`/`្ដ` substitution treats those two forms as equivalent.
- The evaluation scores **normalized text similarity**, not strict byte-for-byte or visual-layout similarity. Line breaks and spacing layout are outside the scope of the metric.

### 6.2 Levenshtein edit distance

Both CER and WER use the same dynamic-programming Levenshtein distance (`_sequence_distance`), where match cost is 0 and insertion, deletion, and substitution each cost 1:

```text
D[i, 0] = i
D[0, j] = j
D[i, j] = min(D[i-1, j] + 1,
              D[i, j-1] + 1,
              D[i-1, j-1] + (a[i] != b[j]))
edit_distance(a, b) = D[len(a), len(b)]
```

Transpositions are not treated as a single edit; they decompose into the edits required by the recurrence.

### 6.3 Character Error Rate (CER)

CER compares the normalized strings directly, character by character over Python string code points (not Khmer grapheme clusters):

```text
CER = character_edit_distance(reference, prediction) / max(len(reference), len(prediction))
```

- CER = 0 means the normalized strings are identical.
- The **max-length denominator** bounds CER to [0, 1] even when the prediction is longer than the reference.
- If both strings are empty, the equality shortcut returns 0 before division.
- A single edit on a short line yields a large CER. Example: reference `ចូរបំភ្លឺ` (9 normalized code points) vs prediction `រៀវភ្លឺ` (7 normalized code points) needs 4 edits and gives 4/9 = 0.4444. Extreme case `នេះ។` (4 code points) vs `158` (3 digits) needs 4 edits and gives 4/4 = 1.0.

Note that Khmer combining marks and coeng are separate Python characters, so a diacritic/subscript edit is weighted as one code-point edit. This is a deliberate, clearly defined convention, not grapheme-cluster CER.

### 6.4 Word Error Rate (WER)

WER tokenizes the normalized strings with `khmercut.tokenize` (Khmer word segmentation) and computes Levenshtein distance over tokens:

```text
WER = word_edit_distance(reference_tokens, prediction_tokens) / max(len(reference_tokens), len(prediction_tokens))
```

Because whitespace is removed before tokenization, the tokenizer segments Khmer text from its orthography rather than from spaces. A substitution, insertion, or deletion of a token each costs 1.

WER is much more sensitive to token boundaries than CER. For example, `សេចក្តីអធិប្បាយ` -> `សេចក្តីអជិប្បាយ` has CER 1/15 = 0.0667 (one character change), but WER = 1.0 because the changed character alters the khmercut word segmentation.

### 6.5 Aggregation and exact match

- Reported CER and WER are **macro-averages**: each image's score is computed first, then averaged with equal weight per image. They are not corpus-level concatenation metrics.
- Exact match counts images with normalized CER exactly 0.
- Because the denominator is `max(len(ref), len(pred))` rather than the more common `len(ref)`, scores are bounded at 1 and are **not directly comparable** to papers using reference-length denominators. Comparisons must use the same normalization, tokenizer, denominator, and aggregation.

---

## 7. Results on the Held-Out Test Set

### 7.1 Main result table

Evaluated on 217 test images:

| Metric        |               Result | Definition                                        |
| :------------ | -------------------: | :------------------------------------------------ |
| Mean CER      |         **11.3349%** | macro-average per-image CER                       |
| Median CER    |          **8.3333%** | middle per-image CER                              |
| CER Q1 / Q3   |       2.08% / 15.38% | interquartile range                               |
| Mean WER      |         **32.0584%** | macro-average per-image WER                       |
| Median WER    |         **30.0000%** | middle per-image WER                              |
| Exact match   |  **23.96% (52/217)** | normalized prediction equals normalized reference |
| CER <= 0.10   | **59.00% (128/217)** | near-perfect lines                                |
| CER <= 0.20   | **82.49% (179/217)** | within one-fifth edit rate                        |
| CER > 0.50    |    **0.92% (2/217)** | high-priority failures                            |
| CER = 1.00    |    **0.46% (1/217)** | single worst-case image                           |
| Min / Max CER |      0.0000 / 1.0000 |                                                   |
| Min / Max WER |      0.0000 / 1.0000 |                                                   |

### 7.2 Per-image CER distribution

| Per-image CER range   | Images |  Share |
| :-------------------- | -----: | -----: |
| Exact match (CER = 0) |     52 | 23.96% |
| 0 < CER <= 0.10       |     76 | 35.02% |
| 0.10 < CER <= 0.20    |     51 | 23.50% |
| 0.20 < CER <= 0.50    |     36 | 16.59% |
| CER > 0.50            |      2 |  0.92% |

Quartiles (inclusive method): Q1 = 0.0208, median = 0.0833, Q3 = 0.1538.

### 7.3 Heatmap visualization

The file `artifacts/evaluation/test_cer_heatmap.png` shows all 217 test images sorted from highest to lowest CER in a single vertical strip, with a color bar from 0.0 (pale yellow) to 1.0 (dark red). The visual distribution is dominated by pale/low-error cells with a thin warm band at the top. **The highest CER is 1.0, reached by exactly one image.** The second-highest is 0.9246, and all remaining images are at or below 0.4722, so the dark red region is essentially two cells at the top of the ranking.

### 7.4 Highest-CER examples

| Image ID    |    CER |    WER | Reference (GT)                                         | Prediction (abbreviated)                                  |
| :---------- | -----: | -----: | :----------------------------------------------------- | :-------------------------------------------------------- |
| P-DFBMX6_06 | 1.0000 | 1.0000 | `នេះ។`                                                 | `158`                                                     |
| P-YMCDP8_17 | 0.9246 | 0.9853 | `ភាសា អក្សរសិល្ប៍ ...`                                 | erroneous opening then `សិស្ស` repeated 59 times          |
| P-FFPH5H_12 | 0.4722 | 0.9000 | `នៅតំបន់ខាងលិចជាប់ប្រទេសថៃនៅភាគខាងជើង`                 | `ហៅតំបម់ខាងលិច បប់ ១៩៧ ថែ អៅបាគខាង របីទ`                  |
| P-TUUBLB_01 | 0.4444 | 1.0000 | `ចូរបំភ្លឺ`                                            | `រៀវភ្លឺ`                                                 |
| P-PJY38G_14 | 0.4130 | 0.6667 | `នៅក្នុងប្លោកលំអងខ្ចី មានកោសិកាមេឈ្មោះ មីក្រូស្ប៉`     | `អោកទបៀកល័អុទខ្ទីមានកោសិកាបេឈ្មោះប៊ិក្ខស្ប៉`              |
| P-FFPH5H_10 | 0.4118 | 0.6667 | `ប្រទេសម៉ាឡេស៊ីគឺ`                                     | `(0) ទសម៉ាទ្យេស៊ីគឺ`                                      |
| P-WL9UQ4_13 | 0.3704 | 0.8462 | `ច្រើនស្ថិតនៅលើផ្ទៃអណ្តាត ប៉ុន្តែក៏មានខ្លះដែរនៅលើផ្ទៃ` | `ច្រើនស្តេតនៅលើវិធុសណ្តាត ប៉ុវន្តីកីសានខ្លាំងរនៅរលីវ័ធ្ទ` |
| P-JN2W42_12 | 0.3611 | 0.5455 | `- ផ្នែកខាងចុងអណ្តាត រួសនឹងរសជាតិផ្អែម។`               | `- វិផ្ទុកហងចុងសណ្តាតរួសនឹងសេជាតិ៖ផូម។`                   |
| P-N5FRXL_14 | 0.3542 | 0.8462 | `ជាដើម។ មួយវិញទៀតគឺខាងផ្នែកចំណេះដឹងដែលមានដូចជាជំនឿ`    | `ជាទើម ៧ មួយវិញទៀតគឺហងឆ្នេកចំលោះមំងលេលមាននូវធាជាដនឿ`      |
| P-G6PS5L_03 | 0.3478 | 0.8889 | `ពាក្យសម្បថ ព្រេងវាសនា បញ្ញាញាណ ការទស្សទាយ`            | `ពាក្យសម្ទូច់ ព្រេងវាសំទា ឬព្វព្វព្យាណ ការទស្សរទាយ`       |

### 7.5 Secondary analyses (computed from `prediction_cer_wer.csv`)

**By ground-truth line length** (non-whitespace code points):

| GT length bucket | Images | Exact match | Mean CER | Mean WER |
| :--------------- | -----: | ----------: | -------: | -------: |
| 1-10             |     28 |  18 (64.3%) |    9.96% |   22.62% |
| 11-20            |     49 |  18 (36.7%) |   10.12% |   29.97% |
| 21-30            |     20 |   4 (20.0%) |    9.76% |   36.08% |
| 31-40            |     30 |   4 (13.3%) |   13.24% |   35.06% |
| 41-60            |     87 |    8 (9.2%) |   12.24% |   34.38% |
| 61+              |      3 |    0 (0.0%) |    8.99% |   30.04% |

Average GT length is 31.7 non-whitespace characters (median 36). Mean CER stays roughly flat (~10-13%) across length buckets, while exact-match rate falls sharply with length and mean WER rises.

**CER vs WER relationship:** Pearson correlation between per-image CER and WER is **0.763**. WER exceeds CER by more than 0.20 on 103 of 217 images. Among the 5 images with WER = 1.0, CER ranges from 0.0667 to 1.0.

**Digit behavior:** 25 reference lines contain digits (mean CER 12.02%, 4 exact matches) vs 192 without digits (mean CER 11.25%, 48 exact matches). However, **3 lines whose reference contains no digits received a prediction containing digits** (`P-DFBMX6_06`, `P-FFPH5H_10`, `P-VM9KD2_23`); their mean CER is **49.14%**, and one of them is the CER = 1.0 outlier.

**Normalization effect:** 46/217 predictions are byte-identical to the reference (after trimming outer whitespace), and normalization increases exact matches to 52/217; all 6 extra matches are whitespace-only differences.

---

## 8. Findings and Discussion

### Finding 1: Strong accuracy at very low adaptation cost

The model achieves 11.33% mean CER and 23.96% exact line match after adapting only 1.56% of parameters with LoRA for 2 epochs (3 h 43 min, 5.85 GB peak allocated memory on a T4). This is a practical low-resource recipe: PaddleOCR-VL's pretraining provides a strong Khmer/document prior, and the adapter specialises it to handwritten line OCR. For a paper, frame this as evidence that compact document VLMs can be adapted to a low-resource script without full fine-tuning or multi-GPU infrastructure.

### Finding 2: The error distribution is right-skewed; average CER is inflated by a few outlier lines

Mean CER (11.33%) is about 3 percentage points above median CER (8.33%), Q3 is 15.38%, and 82.49% of lines have CER <= 0.20. Only 2/217 images exceed CER 0.50. The **highest CER is 1.00 and only one image reaches it**; the second is 0.9246. This pattern should be reported explicitly: the model is not uniformly mediocre; it is very accurate on most lines and fails catastrophically on a tiny tail. Reporting mean, median, quartiles, and the exact-match/high-error counts together gives a much more honest picture than mean CER alone.

### Finding 3: The CER = 1.0 case is a short-line numeral hallucination, not a general collapse

`P-DFBMX6_06` has the 4-code-point reference `នេះ។` and the prediction `158` (3 digits). With the max-length denominator, 4 edits / max(4,3) = 1.0. This single line sits at the absolute maximum of the metric despite being only 4 characters long. It illustrates two things: (a) short lines dominate macro CER when they fail because there is no length buffer, and (b) the model occasionally hallucinates numerals in place of very short Khmer text. The same failure mode appears in `P-FFPH5H_10` (`(0)` prepended) and `P-VM9KD2_23` (`2.` instead of `ខ.`). These 3 digit-hallucination cases have mean CER 49.14%, with the short-line cases suffering most. The model's training data and gold labels are Khmer line transcriptions; numeric lines and list markers are sparse, so short numeric/ordinal lines are a known weak spot. A paper should report this as a qualitative failure mode and, if possible, add digit/list-marker training examples.

### Finding 4: A single degenerate repetition loop produces the second-worst score

`P-YMCDP8_17` begins with plausible Khmer tokens and then repeats `សិស្ស` 59 times; the reference is a 56-character list about language/literature/tradition. The prediction loop yields CER 0.9246 and WER 0.9853. This is characteristic of stochastic decoding with `temperature=1.5` and `min_p=0.1` (and no repetition penalty), not of a steady input-dependent error pattern. Because only 1/217 images shows this, the instance-level damage is small, but it is a severe outlier that inflates macro means. For reproducible evaluation and publication, use greedy decoding (`do_sample=False`) or a fixed seed and add a repetition penalty; at minimum, report how many generations hit the 512-token cap.

### Finding 5: Exact match is length-sensitive while CER is comparatively stable

Short lines are often completely correct: 64.3% exact match for lengths 1-10, versus 9.2% for 41-60 and 0% for 61+. Yet mean CER remains ~10-13% across buckets. This means the model makes a roughly stable number of character errors per line regardless of length, but the probability of a fully error-free line naturally decays with length. Papers should not report only exact match without CER (or vice versa): exact match measures "usable straight-through output" per line, while CER measures character-level transcription accuracy. Both are relevant for downstream use cases.

### Finding 6: WER is much higher than CER and is dominated by Khmer segmentation sensitivity

Mean WER (32.06%) is ~2.8x mean CER (11.33%). For example, `P-YNQLB6_04` has CER 6.67% (one character difference: `ទ` -> `ជ`) but WER 1.0 because the character change alters the khmercut word segmentation and every token mismatches. Several other low-CER lines similarly have WER = 1.0. The CER-WER correlation is nonetheless strong (r = 0.763), so both metrics order examples similarly at a coarse level. For a paper, report CER as the primary character-level metric and WER as a secondary word-level metric, and explicitly state the tokenizer version and max-length denominator, since WER values are not comparable across tokenizers or segmentation conventions.

### Finding 7: Normalization matters and changes the exact-match count

Whitespace is not scored: 6 lines become exact matches only after whitespace removal, moving exact match from 46/217 (21.2%) to 52/217 (24.0%). This is reasonable because Khmer spacing is phrase-level and handwritten spacing is inconsistent, but it must be disclosed: the model's 23.96% exact match is a normalized-text exact match, not a raw spacing-exact match. Additionally, the `្ត -> ្ដ` rewrite and Khmer reordering make some orthographic variants equivalent. Downstream users who care about spacing or byte-exact output should evaluate with an unnormalized metric as well.

### Finding 8: Remaining errors are mostly Khmer visual/orthographic confusions

Inspection of the top 30 error cases shows recurring patterns:

- visually similar Khmer consonants and consonant clusters, e.g. `ប្រ` vs `ហ្រ`, `ថ` vs `ត`, `ទ` vs `ធ`, `ខ` vs `គ`, `ណ` vs `ន`;
- coeng/subscript omissions and substitutions, e.g. `ស្ថិត` -> `ស្តេត`, `ក្បាល` -> `ខ្ញុំក្បាល`, `អណ្តាត` -> `សណ្តាត`;
- dependent-vowel and diacritic confusions, e.g. `ពាក្យ` -> `ពាក្យ`-like variants, `ផ្ទៃ` -> `វិធុ`, `ចំណេះ` -> `ចំលោះ`;
- punctuation and list-marker noise, e.g. inserted `(0)`, `៧`, `៖`, and missing `- ` bullets;
- numeral and Latin-script mixing, e.g. `(SNC)` -> `(s n c)`, `1.3.` -> `13.`, `10` -> `00`.

These are precisely the classes that Khmer-specific normalization (reordering, `្ត/្ដ`) can partially mitigate but not eliminate. The discussion can group errors into visual similarity, subscript/coeng confusion, short-line sensitivity, and numeric/punctuation hallucination.

### Finding 9: Writer-independent test design strengthens the generalization claim, with sample-size caveats

The test split contains 6 writers and 51 pages that do not appear in training. So the 11.33% mean CER is an unseen-writer result, not a random split of the same writers. This is a methodological strength worth highlighting. The caveat is statistical: 217 lines from 6 writers is small, and no per-writer breakdown or confidence intervals are provided. One writer with unusual handwriting could shift the mean noticeably. A paper should report per-writer/per-page strata and bootstrap confidence intervals over lines (and ideally over writers).

### Finding 10: Validation loss was still falling at 2 epochs, and validation monitoring was loss-only

Validation loss decreased monotonically across all 8 evaluations, from 3.3534 at step 200 to 0.9856 at step 1578, and the final checkpoint was the lowest-loss checkpoint. There is no evidence of overfitting, but also no evidence that 2 epochs is optimal: the model was still improving when training stopped, so 2 epochs should be treated as a lower bound rather than a converged setting. The Trainer summary `train_loss = 1.1727` averages early high-loss steps and should not be mistaken for the final fit quality (final logged batch losses were ~0.36-0.38). Checkpoint selection used validation loss rather than validation CER, and no validation CER curve is available. Future work should compute validation CER per epoch, try 3-5 epochs or early stopping, and include `learning_curves.png` (generated by the notebook but not committed) alongside `artifacts/training/training_log.csv`.

---

## 9. Limitations and Threats to Validity

1. **Small, narrow test set:** 217 lines from 51 pages and 6 writers, all internal gold. Results may not transfer to other handwriting styles, cameras, paper, or domains. No per-writer breakdown is reported.
2. **Macro-only, max-length metrics:** Reported CER/WER use per-image macro averages and `max(len(ref), len(pred))` denominators. Scores are bounded at 1 and are not comparable to reference-length-normalized corpus metrics. Micro-averaged and reference-denominator numbers are not reported.
3. **Code-point CER:** Khmer grapheme clusters are not segmented; combining marks and coeng count as separate code points. This is a valid but specific convention and should be stated when comparing to other Khmer OCR papers.
4. **WER depends on khmercut:** Tokenization version and behavior affect WER substantially; version pin is not recorded in the evaluation artifacts.
5. **Normalization erases layout:** Whitespace removal means spacing and line-layout errors are invisible to the reported metrics; punctuation is scored only as characters.
6. **Cached, stochastic predictions:** The test predictions were generated earlier and cached; the current report run did not re-run inference. Generation used sampling (`temperature=1.5`, `min_p=0.1`, `use_cache=False`) without a recorded seed, so results are not bit-reproducible and include at least one degenerate repetition failure.
7. **Training/inference prompt-order mismatch:** The training JSONL builder puts the text instruction `OCR:` before the image in the user message, while `inference.py` puts the image before the text. The model still performs well, but for strict reproducibility the prompt order should be made identical and the effect checked.
8. **Single training run:** One seed (3407), one LoRA configuration, no repeat runs or ablations (rank, learning rate, epochs, quantization, target modules). No confidence intervals or significance tests.
9. **Validation loss is not CER:** Checkpoint selection and reported "best val loss" use token-level loss, not validation CER.
10. **Artifact naming drift:** `doc.md` references `test_predictions.csv`, `test_predictions_metrics.csv`, and `test_evaluation_report.md`, while the repository contains `artifacts/evaluation/predictions.csv`, `artifacts/evaluation/prediction_cer_wer.csv`, and `artifacts/evaluation/test_evaluation_results.html`. The mapping should be documented when archiving for a paper.

---

## 10. Code Verification Notes

The notebook `train/train_khmer-handwritten-ocr.ipynb` and supporting scripts were inspected and cross-checked against the reported outputs.

| Item                                                       | Verified behavior                                                                                                        | Status / note                                                                                   |
| :--------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------- |
| Dataset loading (cells 9, 14)                              | JSONL records store image paths; `set_transform(open_images)` lazily opens RGB images                                    | Correct; avoids loading all pixels into RAM                                                     |
| LoRA setup (cell 12)                                       | `r=16`, `alpha=32`, dropout 0.05, 12 target modules; 15,190,016 trainable / 973,778,752 total (1.56%)                    | Matches logged trainer output                                                                   |
| Collator (cell 16)                                         | Response-only masking enabled; `ignore_index=-100`; `max_seq_length=2048`; dynamic `resize="max"`                        | Confirmed by output                                                                             |
| Trainer config (cell 16)                                   | 2 epochs, effective batch 16, lr 2e-4, linear warmup 0.03, fp16, eval every 200 steps                                    | Confirmed by output                                                                             |
| Training run (cell 18)                                     | 1,578 steps, 3 h 43 min 04 s, peak allocated 5.85 GB, peak reserved 6.75 GB, final eval loss 0.9856                      | Confirmed from notebook output                                                                  |
| Validation evaluations (cells 18, 20)                      | 8 logged points; val loss falls monotonically 3.3534 -> 0.9856; best is final                                            | Confirmed in `artifacts/training/training_summary.json` and `artifacts/training/training_log.csv` |
| Training log (`artifacts/training/training_log.csv`, `artifacts/training/training_summary.json`) | 157 train rows + 8 eval rows + final summary; `train_loss` 1.1727; FLOPs 3.655e16; one `grad_norm = nan` at step 230     | Newly added artifacts; values match notebook output; nan is isolated                            |
| Test inference/evaluation in notebook                      | Notebook ends at saving LoRA and writing summary; no test inference or CER/WER cells                                     | Evaluation was done externally on cached predictions; `doc.md` records this                     |
| Prompt order                                               | Training JSONL: text `OCR:` then image. `inference.py`: image then text `OCR:`                                           | **Mismatch**; align for reproducibility                                                         |
| Decoding                                                   | `inference.py`: `temperature=1.5`, `min_p=0.1`, `use_cache=False`, `max_new_tokens=512`; no seed/greedy flag             | Stochastic; likely cause of repetition loop; not recorded in CSV                                |
| CER/WER code (`shared/metrics.py`, repo root)              | Normalizes then Levenshtein; CER over code points; WER over `khmercut` tokens; max-length denominator; macro aggregation | Matches `doc.md`; verified against recomputed CSV values (mean CER 0.113349, mean WER 0.320584) |
| Predictions CSV columns                                    | `image_id, gt, prediction`; 217 rows                                                                                     | Complete                                                                                        |
| Per-image metrics CSV                                      | `image_id, gt, prediction, cer, wer`; 217 rows; sorted analysis reproducible                                             | Complete; highest CER = 1.0 exactly once                                                        |

---

## 11. Recommendations for the Paper and Future Work

1. **State the metric convention prominently.** Report macro mean/median CER, WER, exact match, Q1/Q3, and the high-error counts. Note the max-length denominator and that values are not directly comparable to reference-length CER papers.
2. **Include per-writer and per-length results,** with bootstrap confidence intervals over lines (and over writers if feasible). The 6-writer test set is a key generalization claim; show it.
3. **Re-run test inference deterministically** (greedy `do_sample=False`, or fixed seed with `temperature`/`min_p`) and save generation settings alongside predictions. Recompute the reported numbers and check whether the repetition-loop outlier disappears.
4. **Align the prompt order** between training JSONL and `inference.py`, and document the exact processor/chat template used.
5. **Compute validation CER per checkpoint** rather than relying only on validation loss, and consider a small epoch/rank ablation.
6. **Add a micro-averaged CER and a reference-length CER** as supplementary metrics so readers can compare with the wider OCR literature.
7. **Report an error taxonomy** (visual consonant confusion, coeng/subscript errors, vowel/diacritic errors, digit/punctuation hallucination, degenerate repetitions) with 3-5 illustrative examples, and report exact counts for the digit-hallucination subset and the repetition failure.
8. **Use the existing comparison models** in the project (PP-OCRv5, Tesseract, CRNN, NetraOCR) to position the 11.33% CER result in the model benchmark table, and report parameter count, trainable parameter share, training time, and peak memory (all available here for PaddleOCR-VL).
9. **Archive exact artifact names and versions** (README mapping from `doc.md` names to repository files, `khmercut` version, model revision, package pins).

---

## 12. Suggested Paper-Ready Text

### Suggested results paragraph

> On the held-out 217-line Khmer handwritten test set (6 unseen writers), LoRA fine-tuning of PaddleOCR-VL-0.9B (1.56% trainable parameters, 2 epochs on a single Tesla T4) achieved 11.33% mean CER (median 8.33%, IQR 2.08-15.38%) and 32.06% mean WER (median 30.00%), with 52/217 (23.96%) normalized exact matches. Performance was concentrated at the low-error end: 59.0% of lines had CER <= 0.10 and 82.5% had CER <= 0.20, while only 2/217 (0.92%) exceeded CER 0.50. Exactly one image reached the maximum CER of 1.0, a 4-character line misread as the digits "158"; the second-worst case (CER 0.9246) was a degenerate repetition loop. Mean CER exceeded median CER, indicating a right-skewed error distribution driven by these outliers.

### Suggested figure caption

> **Figure X.** Per-image CER for all 217 held-out test images sorted from highest to lowest. The color scale spans CER 0 (pale yellow) to 1 (dark red). Only one image reaches CER = 1.00 and the second-highest is 0.9246; the remaining images are <= 0.4722, showing that high mean CER is driven by a small tail rather than uniformly high error.

### Suggested limitations paragraph

> Results are based on 217 line images from 51 pages and 6 writers from a single in-domain gold set, so per-writer variability and uncertainty are not fully characterised. CER and WER are macro-averaged per image and use a maximum-length denominator with Khmer-specific normalization and `khmercut` segmentation; they are therefore not directly comparable to evaluations using reference-length denominators, different tokenizers, or unnormalized text. Predictions were generated with stochastic decoding (`temperature=1.5`, `min_p=0.1`) and cached without a recorded seed; one test line exhibited a degenerate repetition loop. Finally, the reported run covers one LoRA configuration and seed, so the optimal rank, epoch count, and checkpoint-selection criterion (validation loss versus validation CER) remain to be established.

---

## Appendix A: Repository Artifact Map

| File                                        | Role                                                                                                                                                |
| :------------------------------------------ | :-------------------------------------------------------------------------------------------------------------------------------------------------- |
| `train/train_khmer-handwritten-ocr.ipynb`    | End-to-end training notebook: config, JSONL fallback, model load, LoRA, lazy dataset, collator, SFTTrainer, training, learning curves, adapter save |
| `inference.py`                              | Loads the LoRA adapter and runs single-image OCR with the PaddleOCR-VL processor                                                                    |
| `shared/metrics.py` (repo root)             | Levenshtein distance, CER, WER, CSV evaluation CLI                                                                                                  |
| `shared/khmer_norm.py` (repo root)          | Khmer syllable reordering and `clean_and_normalize`                                                                                                 |
| `artifacts/evaluation/predictions.csv`       | 217 cached test predictions (`image_id, gt, prediction`)                                                                                            |
| `artifacts/evaluation/prediction_cer_wer.csv` | Per-image scores (`image_id, gt, prediction, cer, wer`)                                                                                            |
| `artifacts/evaluation/test_cer_heatmap.png`  | Sorted per-image CER heatmap (0-1 color scale)                                                                                                      |
| `doc.md`                                    | Evaluation report generated from cached predictions                                                                                                 |
| `artifacts/evaluation/test_evaluation_results.html` | Interactive HTML table of all 217 test results with embedded images, sortable by CER/WER/image ID (initial order: highest CER first)            |
| `artifacts/training/training_log.csv`       | Per-step training log (157 train rows, 8 validation rows, final summary) with loss, grad_norm, LR, epoch, eval metrics                              |
| `artifacts/training/training_summary.json`  | Run configuration, timings, GPU memory, final metrics, and validation history                                                                       |
| `../../data/khmer_handwritten_ocr_dataset/` | Dataset CSVs, JSONL files, images, and dataset README                                                                                               |

**Metric recomputation check:** reading `artifacts/evaluation/prediction_cer_wer.csv` and averaging the 217 rows reproduces mean CER = 0.113349 and mean WER = 0.320584, matching `doc.md` exactly. Counting rows with CER = 0 gives 52, and counting rows with CER = 1.0 gives exactly 1 (`P-DFBMX6_06`).
