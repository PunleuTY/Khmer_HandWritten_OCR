# PP-OCRv5 Mobile for Khmer handwritten line recognition

Individual contribution to the five-member CADT computer vision project. The frozen Stage 10 recognizer uses PP-OCRv5 Mobile fine-tuned with CTC and auxiliary NRTR training, followed by a forward/reverse 5-gram language model, soft Khmer word prior and two GRU language models. Stage 11 tested checkpoint ensembles and retained Stage 10.

Hugging Face model: [`thearatheara/PP-OCRv5-Mobile-Khmer-Handwritten`](https://huggingface.co/thearatheara/PP-OCRv5-Mobile-Khmer-Handwritten).

## Final group-comparison scores (KHCWER)
| Split | Lines | Macro CER (%) | Macro WER (%) |
|---|---:|---:|---:|
| Validation | 194 | 8.22 | 24.01 |
| Official test | 217 | 9.56 | 26.48 |

| Official test category | Lines | CER (%) | WER (%) |
|---|---:|---:|---:|
| Khmer | 215 | 9.58 | 26.55 |
| Latin | 0 | N/A | N/A |
| Mixed | 2 | 7.32 | 18.75 |

The KHCWER evaluation is pinned to commit `17e44f03ad14ec34ecb5dc5c0d2abc596dd45ed3` (KhmerCut 0.2.0, python-Levenshtein 0.28.0 and pandas 2.3.3) and is reproducible through the shared `shared.metrics` evaluator, which matches the upstream implementation. CER/WER are means of per-line ratios multiplied by 100. See `artifacts/evaluation/khcwer_summary.csv` and `.json`. Confirm all five members use the same aggregation.

### Historical ICU development protocol (not KHCWER)
| Split | Lines | CER (%) | ICU WER (%) | Whitespace WER (%) | Exact line accuracy (%) |
|---|---:|---:|---:|---:|---:|
| Validation | 194 | 8.63 | 31.92 | 66.67 | 24.23 |
| Official test | 217 | 9.92 | 40.36 | 67.02 | 26.73 |

**CER is the primary project metric.** The table above this sentence uses the historical ICU protocol. The initial fine-tuned model scored 25.71% validation CER and 88.28% ICU WER; these are not zero-shot baseline or test results. See `artifacts/evaluation/validation_progress.csv` for all stages. The group must compare all approaches on the same official test split and scoring protocol.

## Repository layout
- `notebooks/`: original training, adaptation, decoder experiments and the successful final CPU evaluation.
- `reproduction/`: cached-probability CPU decoder source, including the neural training and reranking code.
- `demo/khmer_line_demo.ipynb`: interactive handwritten line upload and inference, using the frozen model.
- `artifacts/evaluation/predictions.csv`: canonical `image_id,gt,prediction` export for the 217 test lines, derived from `artifacts/evaluation/test_predictions.csv` and the official test labels.
- `artifacts/evaluation/prediction_cer_wer.csv`: per-line KHCWER CER/WER for those predictions produced by `shared.metrics`.
- `artifacts/evaluation/`: requested two-column test predictions and verified metrics; ablation records.
- `TECHNICAL_REPORT.md`: method, results, limitations and references.
- `paper/`: integration notes and slide talking points for team integration.
- `artifacts/model/`: model manifest and publication instructions (binary weights live outside Git).

## Dataset and environment
Use the original authorized TR_data version: `train.csv`, `val.csv`, `test.csv`, and `images/{train,val,test}/` under the dataset root. The CSV columns are `image,text,source`. There are 12,614 training rows (1,606 CADT and 11,008 external before filtering; 12,613 nonblank labels), 194 validation rows, and 217 test rows; validation/test are internal CADT gold data. Do not change the splits or use test text for training/tuning. Dataset images and annotations are not included here. Confirm data redistribution permission with the project owner. Kaggle Linux was used with PaddleOCR source tag `v3.3.0`, PaddlePaddle 3.3.0, ICU 74.2 for the final CPU run, OpenCV, NumPy, pandas, RapidFuzz, and PyTorch for the GRU. The notebooks install dependencies and apply the exact long-line pooling patch. The CPU reproduction scripts from Stages 7–10 use Linux ICU 76. Use an authorized Kaggle account; keep input and output private unless explicitly approved.

## Train and reproduce the experiments
1. Import `notebooks/00_original_training.ipynb` into Kaggle, attach TR_data, enable Internet and GPU T4. Run all cells. It downloads the official PP-OCRv5 mobile pretrained recognition weights, initializes the Khmer dictionary and trains for 20 epochs (batch 4, Adam 1e-4). Save the original checkpoint. The recovery notebooks expect the original artifact's SHA-256, not an independently retrained approximate match; newly trained models may differ and need an explicitly documented new experiment identity.
2. Run `01_stage1_adaptation.ipynb` with the original checkpoint, then `02_stage2_adaptation.ipynb` with Stage 1's selected package. Both use 48×1536 input, 1.5× horizontal stretch, target-domain CADT adaptation, batch 16 where the benchmark permits, AMP O1 where verified, and Adam 3e-5. Stage 1 ran three epochs; Stage 2 selected epoch four. Save selected weights after each run. Stage 2 supplies the final visual weights.
3. Optional ablations: Stage 3 inference trials, Stage 4 balanced replay and augmentation. Neither is required for the final model. Stage 4 used about 3,212 samples, Adam 2e-5, and stopped after two epochs. Keep its checkpoint if reproducing Stage 11. Run Stage 5 with Stage 2 and the Khmer stories corpus for the comparison; the selected language prior uses **training labels only**. Run Stage 6 with Stage 2 and TR_data. The fixed notebook includes a JSON serialization repair. Save its `selected` folder and `validation_probabilities.npz`.
4. For CPU experiments, run the scripts in `reproduction/` using Linux ICU 76 and the input files named in their CLI help/source. Stage 7 generates candidates and fits priors, Stage 8 script verifies the frozen decoder (not the full historical 137-trial sweep). Stage 10 training/candidate scoring commands are in `reproduction/stage10/README.txt`; it needs the Stage 8 package, original train/val CSVs, and Stage 6 visual cache. The published Stage 10 package is the exact selected asset. These scripts and historical notebooks are supplied for reproducibility; their end-to-end retraining has not been rerun during packaging.
5. Stage 9 TTA and Stage 11 ensemble are optional ablation notebooks. Stage 11 requires actual Stage 1, Stage 4 and Stage 10 packages. It reproduced Stage 10 validation and retained it. Do not choose models using test results.

## Evaluate the frozen model (recommended)
1. Obtain the unchanged `Stage10_best_model.zip` from the project owner or authorized model repository. Verify the SHA-256 in `artifacts/model/manifest.json`.
2. Attach TR_data and Stage 10 only in Kaggle. Open `notebooks/12_final_evaluation_cpu.ipynb`. Keep `MODE='FINAL_ONLY'`, `DEVICE='cpu'`, accelerator None, Internet on. Set `SELECTED_DIR` only if discovery is ambiguous. Run all cells. The notebook verifies asset fingerprints and validation error counts before test evaluation. Use a fresh output folder when rerunning.
3. Download `test_metrics.json`, `test_by_script.csv`, and `test_predictions.csv`. The original notebook emits an extra image column; the submission CSV here contains **exactly** `line_id,predicted_text`, UTF-8, all 217 rows in original test order. For a separate score check use the team's shared evaluator: `python -m shared.metrics artifacts/evaluation/predictions.csv --output khcwer_scores.csv`. The earlier ICU artifacts are preserved below as historical development metrics only; no model-specific evaluation script is shipped.

Historical ICU evaluation only: CER = total character Levenshtein distance / total reference Unicode code points. WER = total token edit distance / total reference tokens, with ICU Khmer locale `km_KH`; all non-whitespace segments, including punctuation, are kept. NFC and U+200B removal apply to both labels and predictions. Whitespace WER is also reported. Script categories are derived from reference Unicode letters/marks, not official tags. No Latin-only test lines were found under this rule. Use KHCWER for the team comparison, not these historical ICU scores.

### Rescore with KHCWER (no retraining or inference)
The successfully executed `notebooks/13_khcwer_rescore.ipynb` consumes the original private input archive, `KHCWER_private_inputs.zip`, obtained from the project owner. It includes test/validation CSVs with `name,gt,ocr`, already NFC-normalized, matched by image ID. These input files and per-line outputs contain private reference text and are intentionally excluded from Git. Attach the archive and the project repository (or its `shared/` folder) privately in Kaggle, or set `KHMER_OCR_ROOT`, use CPU and Internet ON, and run all cells. The notebook checks exact hashes, scores with `shared.metrics`, records the pinned KHCWER provenance, and saves aggregate results plus per-line evidence privately. The recorded KHCWER input hashes are in `artifacts/evaluation/khcwer_summary.json`. No model or GPU is required for rescoring.

For new predictions rather than the exact frozen run, score a CSV with `python -m shared.metrics input.csv --output output_wer_cer.csv` (columns `gt` plus `prediction`/`ocr`), or prepare input.csv in a separate private checkout of the same KHCWER commit and run the upstream script. Match the split, NFC preparation, script classification, versions and macro aggregation across all models. Historical ICU metrics remain in `artifacts/evaluation/test_metrics.json`, `artifacts/evaluation/test_by_script.csv`, and `artifacts/evaluation/validation_progress.csv`; do not use them for the group KHCWER comparison.

## Demo
Import `demo/khmer_line_demo.ipynb` into an interactive Kaggle session, attach the Stage 10 model only, enable Internet and CPU, run setup cells, then use the upload widget and Recognize button. If the widget is unsupported, attach a single-line image as a private dataset and set `IMAGE_PATH` in the last cell. The demo reuses the exact frozen decoder and does not require labels or training data. It is syntax-checked and shares code with the successful evaluation. Three cached-probability decoder tests matched frozen Stage 10 predictions exactly using local ICU 76; the new interactive upload UI still needs a live Kaggle smoke test. Do not claim a full-page OCR detector: it expects a cropped line.

## Model release and team integration
The model is published at [`thearatheara/PP-OCRv5-Mobile-Khmer-Handwritten`](https://huggingface.co/thearatheara/PP-OCRv5-Mobile-Khmer-Handwritten); `artifacts/model/manifest.json` records the same URL. The manifest intentionally has no invented revision or file IDs beyond the archive and asset hashes. Keep raw datasets, private labels and large checkpoints out of Git. Copy this folder into the team's repository under `models/ppocrv5/` on a feature branch, open a pull request to the agreed integration branch and have a teammate review. The paper draft is not the full ACET paper; merge its methods, results, limitations and references into the common template. The group must add other members' actual results and the zero-shot baseline.
