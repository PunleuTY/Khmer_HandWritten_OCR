# Pretrained Netra-OCR baseline

The original Netra Lab recognizer achieved **43.57% CER** and **67.93% WER** on all **217 official test lines** using KHCWER. Our team ran it zero-shot, without training or fine-tuning.

## Package contents

- `inference.py` contains the standalone CLI and importable `recognize()` function.
- `evaluate/eval_evaluate_netra_baseline.ipynb` rescores the saved predictions or reruns the baseline.
- `artifacts/evaluation/predictions.csv` contains only `image_id, gt, prediction` for the 217 test lines.
- `artifacts/evaluation/prediction_cer_wer.csv` contains per-line CER/WER for the canonical predictions; `artifacts/evaluation/evaluation_details.csv` preserves script/source metadata and edit counts. The pre-existing `artifacts/evaluation/prediction_cer_wer_zeroshot.csv` is retained as a legacy export.
- `artifacts/evaluation/` contains the official summary, per-script table, error distribution and four evaluation plots.
- `TECHNICAL_REPORT.md` records the setup and findings.

## Install and run inference

From this folder on Windows with Python 3.11:

```powershell
python -m venv .venv-netra
.\.venv-netra\Scripts\python.exe -m pip install -r requirements-netra.txt
.\.venv-netra\Scripts\python.exe inference.py --image sample.png
```

With the environment active, use `python inference.py --image sample.png` or import `recognize` from `inference`. Provide a cropped handwritten line. The wrapper uses the official Netra-OCR 1.1.0 predictor with AR decoding and beam width 3. The pretrained checkpoint downloads automatically from the pinned official Hub revision and reuses the normal Hugging Face cache. For a fully cached run, set `HF_HUB_OFFLINE=1`. CUDA is used when available by the package, with CPU support. The archived run used PyTorch 2.13.0+cu130 on NVIDIA GeForce RTX 3050 6GB Laptop GPU. Install a compatible matching PyTorch and torchvision build for your hardware.

## Evaluate

Create a separate Python 3.11 evaluation environment with `python -m pip install -r requirements.txt` and select it as the notebook kernel. Start Jupyter from this folder or `evaluate/`. Obtain the authorized dataset with `test.csv` and `images/test/` and set `DATASET_DIR` if the dataset is elsewhere. The fingerprint check requires the official split and original image bytes.

Run the notebook with `USE_SAVED_RESULTS=True` to rescore the shipped predictions, or set it to `False` and point `NETRA_PYTHON` at the inference environment to rerun all 217 images. New results are written to `runs/netra_baseline/`. The notebook scores with the shared `shared.metrics` evaluator (repo root), which matches [KHCWER at the pinned commit](https://github.com/keosaly/KHCWER/tree/17e44f03ad14ec34ecb5dc5c0d2abc596dd45ed3).

Original recognition code and checkpoint by [Netra Lab](https://github.com/netra-ai-lab/Netra-OCR). See the [published checkpoint and attribution](https://huggingface.co/Darayut/khmer-text-recognition/tree/3c29a40302ee5d6baaf97b50c75ca0421683cd8b) and [technical report](TECHNICAL_REPORT.md). Raw images and model weights are external dependencies. Confirm permission before publishing test transcriptions.
