"""Run NetraOCR (fine-tuned on Khmer handwriting) on cropped text-line images.

    from inference import run_ocr
    run_ocr("line.png")                    # NetraOCR-FT, gold + public (default)
    run_ocr("line.png", model="ft_gold")   # gold-only fine-tune
    run_ocr("line.png", model="baseline")  # published NetraOCR, no fine-tuning

    python inference.py line.png [more.png ...] [--model ft_all|ft_gold|baseline]

Needs: pip install -r requirements.txt
The fine-tuned ONNX bundles are not in git: put them in models/netra_ft/weights/<model>/recognition/
(or set NETRA_WEIGHTS to the folder that holds netra_ft_all/ and netra_ft_gold/).
The baseline downloads the published model from Hugging Face on first use.
"""
# Standard-library imports.
import argparse
import os
from pathlib import Path

# Third-party image import.
from PIL import Image

# Weight locations and model registry.
HERE = Path(__file__).resolve().parent
WEIGHTS = Path(os.environ.get("NETRA_WEIGHTS", HERE / "weights"))
MODELS = {
    "ft_all": WEIGHTS / "netra_ft_all" / "recognition",    # submitted model (test CER 12.71%)
    "ft_gold": WEIGHTS / "netra_ft_gold" / "recognition",  # gold-only fine-tune (test CER 13.71%)
    "baseline": None,                                      # published NetraOCR (test CER 45.78%)
}

# Cache of loaded recognizers by model name.
_loaded = {}


# Lazily build and cache a recognizer for the chosen model.
def _recognizer(model: str):
    if model not in MODELS:
        raise ValueError(f"unknown model '{model}'; choose from {list(MODELS)}")
    if model not in _loaded:
        from netra_ocr.inference import Recognizer
        from netra_ocr.models import source
        bundle = MODELS[model]
        # Verify local ONNX bundle exists.
        if bundle is not None and not (bundle / "encoder.onnx").is_file():
            raise FileNotFoundError(f"ONNX bundle not found: {bundle} (see the module docstring)")
        # greedy autoregressive decoding, CPU: the setting used for every reported result
        _loaded[model] = Recognizer(str(bundle) if bundle else source("ar"), device="cpu")
    return _loaded[model]


# Recognize one cropped text-line image.
def run_ocr(image_path, model: str = "ft_all") -> str:
    """One cropped handwritten line image -> recognized text."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")
    with Image.open(path) as im:
        return _recognizer(model)(im.convert("RGB")).text


# CLI entry point.
if __name__ == "__main__":
    # Parse arguments and recognize each image.
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("images", nargs="+")
    ap.add_argument("--model", default="ft_all", choices=list(MODELS))
    a = ap.parse_args()
    for p in a.images:
        print(f"{p}\t{run_ocr(p, a.model)}")
