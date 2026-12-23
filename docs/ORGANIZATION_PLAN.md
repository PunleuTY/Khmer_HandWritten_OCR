# Repository Organization Plan

Status: **approved** — executing phase by phase, with a review checkpoint after each phase.
Scope: `models/`, shared evaluation utilities, dataset access, `OCR_Demo/`, and top-level docs.
Not in scope: `paper/`, `slides/`, or changing any reported metrics.

Approved decisions: see §9. Current phase: **Phase 3 complete — canonical predictions normalized before Phase 4 moves**.

## 1. Current state

### Model folders

| Folder                     | Submitted model             | Current layout                                                                                                           |
| -------------------------- | --------------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| `models/tesseract/`        | Tesseract-FT                | `utils/`, `artifacts/`, `inference.py`, `prepare_data.py`, notebook, report, `predictions.csv`, `prediction_cer_wer.csv` |
| `models/crnn_ctc/`         | KhmerHW-CRNN                | `pretrained/`, `artifacts/{training,evaluation}/`, `inference.py`, 2 notebooks, report, `predictions.csv`                |
| `models/netra/`            | NetraOCR-FT                 | `utils/`, `artifacts/`, `inference.py`, notebook, report, `predictions.csv`, `prediction_cer_wer.csv`                    |
| `models/netra_pretrained/` | NetraOCR zero-shot baseline | `artifacts/`, `inference.py`, notebook, report, `predictions.csv`, `prediction_cer_wer.csv`                              |
| `models/ppocrv5/`          | PP-OCRv5-FT                 | `model/`, `notebooks/`, `paper/`, `reproduction/`, `results/`, `tools/`, `demo/`, `inference.py`, report, README         |
| `models/paddleocr_vl/`     | PaddleOCR-VL LoRA           | `utils/`, `artifacts/`, `inference.py`, notebook, report, `predictions.csv`, `prediction_cer_wer.csv`                    |

Problems:

- Three byte-identical copies of the edge-and-error scorer under `models/*/utils/`:
  - `find_cer_wer.py` — SHA-256 `4814556b…d3245c9`
  - `khmer_norm.py` — SHA-256 `b9cceb20…f1a9c54`
- `crnn_ctc`, `netra_pretrained`, and `ppocrv5` fetch/reference KHCWER separately instead of sharing one implementation.
- `OCR_Demo/evaluation/metrics.py` loads a separate KHCWER checkout by `exec`-ing the same two files.
- Artifact organisation is inconsistent: `artifacts/` vs `results/`; predictions are duplicated at folder root and under `artifacts/`.
- Training/evaluation notebooks sit at the model root in some folders and in `notebooks/` in `ppocrv5`.
- Dataset paths are hard-coded per notebook (`DATASET_DIR` heuristic / `/kaggle/input/...`), while the local dataset lives in ignored `data/khmer_handwritten_ocr_dataset`.
- Docs for naming and dataset provenance are scattered (e.g. `models/crnn_ctc/dataset_provenance.md`, `models/ppocrv5/TEAM_MERGE.md`).

### Dataset (local only, gitignored)

`data/khmer_handwritten_ocr_dataset/`:

- `train.csv`, `val.csv`, `test.csv` — columns `image,text,source`; image paths relative to dataset root.
- `train.jsonl`, `val.jsonl`, `test.jsonl` — `images` + `messages` format.
- `images/{train,val,test}/`.
- `README.md` — split counts (train 12,614 / val 194 / test 217), normalisation and provenance.

Root `.gitignore` already ignores `/data`. Code must keep working without the dataset present; only training/evaluation workflows require it.

## 2. Target top-level layout

```text
Khmer_HandWritten_OCR/
├── data/                         # gitignored local dataset (unchanged)
│   └── khmer_handwritten_ocr_dataset/
├── shared/                       # single source of truth for cross-model code
│   ├── __init__.py
│   ├── khmer_norm.py             # canonical normalization
│   ├── metrics.py                # CER/WER/KHCWER + CSV/JSONL evaluation CLI
│   ├── dataset.py                # dataset root resolution, splits, image paths
│   └── tests/
│       ├── test_metrics.py
│       └── test_dataset.py
├── models/
│   ├── tesseract/
│   ├── crnn_ctc/
│   ├── netra_ft/                 # renamed from netra/ (see §6)
│   ├── netra_baseline/           # renamed from netra_pretrained/ (see §6)
│   ├── ppocrv5/
│   └── paddleocr_vl/
├── OCR_Demo/                     # local demo app (unchanged role)
├── docs/
│   ├── ORGANIZATION_PLAN.md      # this file
│   ├── DATASET.md                # dataset contract + provenance
│   └── MODEL_CONTRACT.md         # optional: contract for adding a model
├── paper/
├── slides/
├── pyproject.toml                # editable-install metadata for `shared`
├── requirements-eval.txt         # shared evaluation deps
└── README.md
```

## 3. Shared module design

### `shared/khmer_norm.py`

- One canonical copy of the current Khmer normalizer (same behaviour as the verified duplicate SHA-256 `b9cceb20…`).
- Header/comment documents origin: pinned KHCWER commit `17e44f03ad14ec34ecb5dc5c0d2abc596dd45ed3`.
- Do not rewrite normalization logic as part of restructuring.

### `shared/metrics.py`

- Consolidates `models/*/utils/find_cer_wer.py`:
  - `calculate_cer`, `calculate_wer`, `calculate_text_metrics`
  - CLI: `python -m shared.metrics input.csv --output output_cer_wer.csv`
  - Add a JSONL-capable evaluation entry point that can read the dataset's `messages` format and emit `image_id,gt,prediction,cer,wer`.
- Output schema remains `image_id, gt, prediction, cer, wer` for CSV compatibility.
- Provenance and parity:
  - Add `shared/tests/test_metrics.py` with synthetic known-answer tests.
  - Add an optional parity test against KHCWER commit `17e44f03ad14ec34ecb5dc5c0d2abc596dd45ed3` when its checkout is available; otherwise the synthetic tests run offline.
- Import strategy:
  - Prefer installing the repo root as editable (`pip install -e .` from a minimal root `pyproject.toml`) **or**
  - Keep a tiny notebook bootstrap that adds the repo root to `sys.path` and then `from shared.metrics import ...`.
  - Notebooks running standalone on Kaggle get `shared/` via the same repo clone/upload or through `PYTHONPATH`.
- Model `utils/` folders are removed after migration. If a notebook still needs the old import path during transition, keep only a thin shim that re-exports from `shared`, then delete it. (`ppocrv5`'s pinned KHCWER reference may remain as an evaluation-provenance option, not as a second scorer implementation.)

### `shared/dataset.py`

- `resolve_dataset_root(explicit: Path | None = None) -> Path`
  1. explicit argument
  2. environment variable `KHMER_OCR_DATASET_DIR`
  3. default `data/khmer_handwritten_ocr_dataset` relative to repo root
- `split_paths(split)` / `load_split(split)` for `train`, `val`, `test`; supports CSV (`image,text,source`) and JSONL.
- `resolve_image(row, split)` resolves paths relative to the dataset root.
- `validate_layout(root)` checks required files and split counts; `fingerprint(root)` for optional provenance checks.
- Dataset module imports nothing model-specific and has no network access. Missing dataset raises a clear error only when a training/evaluation function is actually called.

### `shared` requirements

- `requirements-eval.txt` at repo root for shared evaluation dependencies: `khmercut==0.2.0` (`Levenshtein` is only needed for the optional upstream-KHCWER parity test).
- Each model keeps its own runtime `requirements.txt`; evaluation-only deps are documented once.

## 4. Standard per-model contract

Every model folder follows this minimum layout; model-specific subfolders are allowed inside `train/` or `evaluate/` when a model needs stages.

```text
models/<model_key>/
├── README.md                 # summary, results table, how to run
├── requirements.txt          # runtime deps for inference
├── inference.py              # exposes run_ocr(image_path) -> str
├── technical_report.md       # approved: stays at model root
├── train/                    # training notebooks/scripts
├── evaluate/                 # evaluation/rescoring notebooks/scripts
└── artifacts/
    ├── model/                # weights, adapters, ONNX, traineddata
    ├── training/             # logs, histories, summaries, curves
    └── evaluation/           # canonical metrics.json, per-line CSV/JSONL, plots
```

Rules:

- Notebook files moved into `train/` or `evaluate/` get `train_`/`eval_` prefixes (approved); model-specific exceptions are listed per model during Phase 4.
- One canonical prediction file per model: `artifacts/evaluation/predictions.csv` with only `image_id,gt,prediction`; per-line scores go in a sibling `prediction_cer_wer.csv` (`image_id,gt,prediction,cer,wer`), not extra columns in `predictions.csv`.
- All paths in README/report/notebooks point to `artifacts/evaluation/…`.
- `khm_handwriting.traineddata` stays tracked in git (approved) and lives at `artifacts/model/`. Other weights stay out of git per model `.gitignore`; root `.gitignore` owns common weight/cache patterns, model `.gitignore` keeps only model-specific rules.
- `inference.py` remains standalone per model (different runtimes/preprocessing), but every model scores through `shared.metrics`.
- `models/crnn_ctc/pretrained/` stays at model root (approved) because `inference.py` imports it.

### Mapping from current state

| Model              | Rename/keep                           | Moves to perform                                                                                                                                                                                                                                                                                                                                                                                                              |
| ------------------ | ------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `tesseract`        | keep name                             | `utils/` → delete (use `shared`); `tesseract_khmer_finetune.ipynb` → `train/` or `evaluate/` as appropriate; `artifacts/khm_handwriting.traineddata` → `artifacts/model/` (stays tracked); metrics/plots stay `artifacts/evaluation/`; root predictions → `artifacts/evaluation/`; `technical_report.md` stays at root; `prepare_data.py` → `train/` or `evaluate/`.                                                          |
| `crnn_ctc`         | keep name                             | `pretrained/` stays at model root (approved) as an architecture/config dependency of `inference.py`; `fine_tune.ipynb` → `train/`; `evaluate.ipynb` → `evaluate/`; root `predictions.csv` → `artifacts/evaluation/`; report stays at root; `dataset_provenance.md` → merge into `docs/DATASET.md`; replace its own KHCWER fetch with `shared.metrics` where possible.                                                         |
| `netra`            | rename to `netra_ft` (approved)       | `utils/` → delete; `artifacts/` → split model/training/evaluation; root predictions → `artifacts/evaluation/`; report stays at root; notebook → `train/` + `evaluate/` or keep one notebook under `train/`; `inference.py` stays; weights remain external (`NETRA_WEIGHTS`).                                                                                                                                                  |
| `netra_pretrained` | rename to `netra_baseline` (approved) | `artifacts/` normalize; root predictions → `artifacts/evaluation/`; report stays at root; notebook → `evaluate/`; `requirements-netra.txt` → `requirements.txt` or document runtime env clearly.                                                                                                                                                                                                                              |
| `paddleocr_vl`     | keep name                             | `utils/` → delete; root predictions → `artifacts/evaluation/`; `khmer-handwritten-ocr.ipynb` → `train/` + `evaluate/` (or keep a single notebook under `train/`); report stays at root; artifacts split into training/evaluation subfolders.                                                                                                                                                                                  |
| `ppocrv5`          | keep name                             | Preserve `notebooks/` as stage history and `reproduction/` as is; `results/` → `artifacts/evaluation/` (approved; update notebook path references); `model/` → `artifacts/model/` (manifest/docs; binaries fetched); `tools/score_predictions.py` → `evaluate/` and import `shared.metrics`; `paper/` stays model-specific contribution docs; `TEAM_MERGE.md` stays at root or moves to `docs/`; `demo/` stays as model demo. |

Notes:

- `ppocrv5` has the most cross-references (`notebooks/12_final_evaluation_cpu.ipynb`, `reproduction/stage*.py`); its moves should be done last, with path greps afterward.
- `netra_pretrained` is the study baseline; keep it as its own model folder rather than folding it into `netra_ft`, because runtime and artifacts differ.

## 5. Dataset contract

- Keep dataset outside git under `data/khmer_handwritten_ocr_dataset/`; `.gitignore` already has `/data`.
- Code never requires the local dataset to import or run single-image inference.
- Training/evaluation resolves the dataset via `KHMER_OCR_DATASET_DIR` with fallback `data/khmer_handwritten_ocr_dataset`; notebooks set the env var once (or Kaggle path) instead of duplicating heuristics.
- Document expected layout and provenance in `docs/DATASET.md`:
  - CSV columns, JSONL format, image path resolution
  - splits and counts (train/val/test)
  - normalization rule (NFC + zero-width removal + Khmer reorder)
  - provenance note from `models/crnn_ctc/dataset_provenance.md`
- No dataset files or absolute machine paths in committed code/docs.

## 6. Naming decisions (approved)

Approved model folder keys:

| Current            | Approved         | Rationale                                                                                   |
| ------------------ | ---------------- | ------------------------------------------------------------------------------------------- |
| `tesseract`        | `tesseract`      | clear, unchanged                                                                            |
| `crnn_ctc`         | `crnn_ctc`       | matches architecture/paper name; README title is KhmerHW-CRNN                               |
| `netra`            | `netra_ft`       | distinguishes fine-tuned submission from baseline; matches `OCR_Demo/inference/netra_ft.py` |
| `netra_pretrained` | `netra_baseline` | matches `OCR_Demo/inference/baseline.py`                                                    |
| `ppocrv5`          | `ppocrv5`        | unchanged                                                                                   |
| `paddleocr_vl`     | `paddleocr_vl`   | matches `OCR_Demo/inference/paddleocr_vl.py`                                                |

The two Netra renames are approved and will occur in Phase 5, after internal layouts are normalized.

## 7. `OCR_Demo` and root docs

- `OCR_Demo/` stays a separate Streamlit app; do not merge it into `models/`.
- Replace its `evaluation/metrics.py` loader with an import from `shared.metrics` (or keep the pinned upstream reference only inside a test), and make `config.py` resolve paths relative to repo root if model folders are renamed.
- Update `OCR_Demo/model_sources.json` and `config.py` only if model directory names change (`crnn_ctc` is not dynamically resolved from `models/` in Hub mode; local mode paths may need updates).
- Update root `README.md`: repository structure reflects `shared/` and standard model layout; add link to `docs/DATASET.md`.

## 8. Migration phases

Each phase should be verifiable before starting the next.

| Phase                               | Status                     |
| ----------------------------------- | -------------------------- |
| 0 — Approval                        | Done                       |
| 1 — Shared scorer                   | Done                       |
| 2 — Dataset helper                  | **Done — awaiting review** |
| 3 — Deduplicate scoring             | Done                       |
| 4 — Normalize artifacts and reports | Pending — predictions done |
| 5 — Model renames                   | Not started                |
| 6 — OCR_Demo + final docs           | Not started                |

### Phase 0 — Approval (Done)

- Plan approved; decisions recorded in §9.

### Phase 1 — Create shared scorer (Done)

Created:

- `shared/__init__.py`
- `shared/khmer_norm.py` — canonical normalization (behaviour identical to former copies)
- `shared/metrics.py` — CER/WER/KHCWER scoring + CSV/JSONL CLI (`python -m shared.metrics`)
- `shared/tests/test_metrics.py`
- `pyproject.toml` — editable package metadata for `shared`
- `requirements-eval.txt` — `khmercut==0.2.0`

Verification:

- `python -X utf8 -m unittest discover -s shared/tests -v` → 14 tests, 13 passed, 1 skipped (optional KHCWER checkout not present).
- Parity against former model scorer on all 13,025 local dataset labels: exact match for normalization.
- Parity on all saved prediction CSVs (four files, 868 rows): exact match for CER/WER.
- No model code changed yet.

### Phase 2 — Dataset helper (Done)

Created:

- `shared/dataset.py` — `resolve_dataset_root` (explicit > `KHMER_OCR_DATASET_DIR` > repo `data/` default), `split_paths`, `load_split` (CSV/JSONL), `resolve_image`, `validate_layout`, `fingerprint`
- `shared/tests/test_dataset.py` — synthetic fixture tests + local-dataset checks that skip cleanly when absent
- `docs/DATASET.md` — dataset contract, API usage, layout, schemas, normalization, verified fingerprints, and provenance consolidated from `data/…/README.md` and `models/crnn_ctc/dataset_provenance.md`
- `shared/__init__.py` exports updated

Verification:

- `python -X utf8 -m unittest discover -s shared/tests -v` → 32 tests, 31 passed, 1 skipped (optional KHCWER checkout).
- Real local dataset validated: train 12,614 / val 194 / test 217, all 13,025 images present, CSV/JSONL agree, fingerprints match the existing provenance convention (train fingerprint matches the pinned `dbcb337e…` value in model code).
- No model code or existing files changed yet.

### Phase 3 — Deduplicate scoring (Done)

- Switched scoring in `models/crnn_ctc/evaluate.ipynb`, `models/netra_pretrained/evaluate_netra_baseline.ipynb`, `models/netra/netra-finetune-kaggle.ipynb`, `models/tesseract/tesseract_khmer_finetune.ipynb`, and `models/ppocrv5/notebooks/13_khcwer_rescore.ipynb` to `shared.metrics` with a repo-root bootstrap (`KHMER_OCR_ROOT` or automatic search; Kaggle notebooks also search `/kaggle/input`).
- Removed ad-hoc KHCWER clone/fetch/exec paths; `ppocrv5` keeps the pinned KHCWER provenance (`repo`, `commit`, upstream hashes) in its rescore manifest while scoring through `shared.metrics`.
- Deleted `models/netra/utils/`, `models/paddleocr_vl/utils/`, and `models/tesseract/utils/`.
- Updated dangling `utils/` and KHCWER-fetch references in model READMEs, technical reports, requirements, and ppocrv5 integration notes.
- Verification:
  - All modified notebook code cells compile; synthetic checks of the Netra baseline parity cell and ppocrv5 summary cell pass.
  - Shared scorer reproduces saved per-line CER/WER exactly across 6 prediction files (1,302 rows; crnn stored as percent, others as ratios).
  - `python -X utf8 -m unittest discover -s shared/tests -v` → 32 tests, 31 passed, 1 skipped (optional KHCWER checkout absent).
  - No training or fresh OCR inference run (no compute required for these checks).

### Phase 4 — Normalize artifacts and reports

- Move predictions/metrics/plots/reports into the standard layout per §4.
- Update README/report/notebook paths and any links.
- Verify: `rg` for old paths (`utils/find_cer_wer`, root `predictions.csv`, `results/`, etc.); run saved-prediction rescoring for every model.

### Phase 5 — Model renames (approved)

- Rename `netra` → `netra_ft`, `netra_pretrained` → `netra_baseline`.
- Update `OCR_Demo/config.py`, `OCR_Demo/README.md`, root `README.md`, all reports/notebooks.
- Verify: OCR_Demo imports resolve; local-mode config paths point to existing folders; Hub-mode unchanged.

### Phase 6 — OCR_Demo + final docs

- Wire `OCR_Demo` to `shared.metrics`.
- Update root README structure and `docs/MODEL_CONTRACT.md` if created.
- Run OCR_Demo tests that do not require the dataset (`tests/test_metrics.py`, download/config tests) and smoke-test inference.
- Verify: `git status` shows only intended moves/edits; no weights or dataset accidentally staged.

## 9. Approved decisions

1. Rename `models/netra` → `models/netra_ft` and `models/netra_pretrained` → `models/netra_baseline`: **approved** (Phase 5).
2. Move `ppocrv5/results/` → `artifacts/evaluation/` and update references: **approved**.
3. `technical_report.md` stays at each model root: **approved**.
4. `models/crnn_ctc/pretrained/` stays at model root: **approved**.
5. `khm_handwriting.traineddata` remains committed in git: **approved** (moved to `artifacts/model/` in Phase 4).
6. Notebooks moved into `train/`/`evaluate/` use `train_`/`eval_` prefixes: **approved**.
