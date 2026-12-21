"""Local paths. Keep model artifacts in their existing folders."""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
BASELINE_DIR = MODELS / "baseline"
NETRA_PYTHON = Path(os.environ.get("NETRA_PYTHON") or
                    ROOT / ".venv-netra" / "Scripts" / "python.exe")
CRNN_DIR = MODELS / "CRNN + CTC"
NETRA_FT_DIR = MODELS / "netra_ft"
NETRA_FT_PYTHON = ROOT / ".venv-netra-ft" / "Scripts" / "python.exe"
PADDLEOCR_VL_DIR = MODELS / "paddleocr_vl"
PADDLEOCR_VL_PYTHON = ROOT / ".venv-paddleocr-vl" / "Scripts" / "python.exe"
KHCWER_DIR = ROOT / "KHCWER"
TESSERACT_EXE = os.environ.get("TESSERACT_EXE", "")
DEVICE = os.environ.get("OCR_DEVICE", "auto")
MAX_PIXELS = 20_000_000
