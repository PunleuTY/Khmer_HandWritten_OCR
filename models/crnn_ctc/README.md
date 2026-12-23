# Khmer handwritten OCR with CRNN + CTC

Experiment 2 is the selected full fine-tune (CNN, BiLSTM and linear CTC classifier). Epoch 13 achieved **11.87% CER** and **36.72% WER** on all 217 official test images.

## Contents

- `pretrained/` contains the author’s architecture and original configuration.
- `artifacts/training/` preserves both experiments’ settings, histories and plots.
- `artifacts/evaluation/` preserves the selected model’s KHCWER summary, per-script and error data, and plots.
- `artifacts/evaluation/predictions.csv` contains only `image_id, gt, prediction` for the 217 test lines.
- `artifacts/evaluation/prediction_cer_wer.csv` contains the per-line CER/WER produced by `shared.metrics`.
- `artifacts/evaluation/experiment_2_full_fine_tune/evaluation_details.csv` retains per-line CER/WER, script/source metadata and edit counts.
- `train/train_fine_tune.ipynb`, `evaluate/eval_evaluate.ipynb` and `inference.py` reproduce the workflows.

## Install and run

Use Python 3.11 with a PyTorch build compatible with your device.

```bash
python -m pip install -r requirements.txt
python inference.py --image sample.png
python inference.py --image sample.png --model-dir path/to/model --device cpu
python inference.py --image sample.png --repo-id Sitharath/khmer-handwritten-crnn-ctc-fine-tune --revision COMMIT_SHA --device cuda
```

The default [model repository](https://huggingface.co/Sitharath/khmer-handwritten-crnn-ctc-fine-tune) is published as `Sitharath/khmer-handwritten-crnn-ctc-fine-tune`. Pass `--repo-id` for another snapshot or update the default only if the model moves. All three files come from a single cached snapshot. Use a published commit for `--revision` to reproduce that snapshot. For offline use, provide a directory with `crnn-ctc-ft.pth`, `config.json` and `vocab.txt`. The checkpoint keeps its safetensors format.

```python
from inference import Recognizer
recognize = Recognizer(model_dir="path/to/model", device="cpu")
print(recognize("sample.png"))
```

## Data and evaluation

Obtain the authorized dataset and configure `DATASET_DIR`. The expected layout is `train.csv`, `val.csv`, `test.csv` plus `images/train/`, `images/val/` and `images/test/`. Each CSV uses `image,text,source`. See [dataset provenance](../../docs/DATASET.md). Confirm permission to publish the reference transcriptions.

Open `evaluate/eval_evaluate.ipynb` from this folder. The default rescoring mode reads `artifacts/evaluation/predictions.csv` and checks the dataset fingerprint. Set `USE_SAVED_RESULTS=False` and supply `MODEL_DIR` or `REPO_ID` for fresh inference. New outputs go under `runs/evaluation/`. The notebook scores with the shared `shared.metrics` evaluator (repo root), which matches the pinned [KHCWER implementation](https://github.com/keosaly/KHCWER/tree/17e44f03ad14ec34ecb5dc5c0d2abc596dd45ed3).

## Training in Kaggle

Attach the authorized dataset and the original author’s `model.safetensors`, `config.json` and `khmer_ocr.py`. Set the dataset and pretrained paths in `train/train_fine_tune.ipynb`. Use the notebook’s two-GPU NCCL setup and start with `RUN_FULL=False` for the smoke test. Set `RUN_FULL=True` to train, with `FREEZE_CNN=True` for Experiment 1 or `False` for Experiment 2. The training notebook retains its KhmerNLTK-based validation metric.

## Attribution

Adapted from [Oun MengHeang’s Khmer handwritten OCR](https://huggingface.co/mengheang/khmer-handwritten-ocr), published under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The adaptation expands the vocabulary and fine-tunes the weights. Redistribution must retain attribution and follow the noncommercial terms. See the [technical report](TECHNICAL_REPORT.md) for results and references.
