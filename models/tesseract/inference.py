"""Tesseract-FT inference for Khmer handwritten text lines.

Usage:
    python models/tesseract/inference.py path/to/line.png [more.png ...]
    # or in Python:
    from inference import run_ocr
    text = run_ocr("line.png")

Needs Tesseract 5 installed (macOS: brew install tesseract; Ubuntu: apt install tesseract-ocr).
The model file is artifacts/model/khm_handwriting.traineddata
(also on Hugging Face: https://huggingface.co/seaklang/Tesseract).
"""
import os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
TESSDATA = os.environ.get("TESSERACT_WEIGHTS", os.path.join(HERE, "artifacts", "model"))
LANG = "khm_handwriting"
PSM = "13"   # raw line: the input is one cropped text line (chosen on the validation set)


def run_ocr(image_path: str) -> str:
    """Read one Khmer handwritten line image and return its text."""
    if not os.path.exists(os.path.join(TESSDATA, LANG + ".traineddata")):
        raise FileNotFoundError(f"{LANG}.traineddata not found in {TESSDATA}")
    r = subprocess.run(
        ["tesseract", image_path, "stdout", "-l", LANG, "--tessdata-dir", TESSDATA, "--psm", PSM],
        capture_output=True, text=True, check=True,
    )
    return r.stdout.strip().replace("\n", " ")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python inference.py image.png [image2.png ...]")
    for p in sys.argv[1:]:
        print(f"{os.path.basename(p)}\t{run_ocr(p)}")
