"""Run the submitted CRNN on one cropped text line."""

# Standard-library imports.
import argparse
import json
from pathlib import Path
import sys

# Third-party imports.
import numpy as np
from PIL import Image
from safetensors.torch import load_file
import torch

# Local CRNN model import.
from pretrained.khmer_ocr import CRNN, greedy

# Paths and Hugging Face model identity.
ROOT = Path(__file__).resolve().parent

HF_REPO_ID = "Sitharath/khmer-handwritten-crnn-ctc-fine-tune"
CHECKPOINT_NAME = "crnn-ctc-ft.pth"
MODEL_FILES = (CHECKPOINT_NAME, "config.json", "vocab.txt")

# Download or verify local model files.
def resolve_model(model_dir=None, repo_id=HF_REPO_ID, revision="main"):
    # Fetch the published snapshot when no local directory is given.
    if model_dir is None:
        from huggingface_hub import snapshot_download
        model_dir = snapshot_download(repo_id=repo_id, revision=revision, allow_patterns=list(MODEL_FILES))
    directory = Path(model_dir).expanduser().resolve()
    # Ensure every required model file exists.
    for name in MODEL_FILES:
        if not (directory / name).is_file():
            raise FileNotFoundError(f"Missing model file: {directory / name}")
    return directory


# Load and validate the trained CRNN checkpoint.
def load_model(device, directory):
    # Read model config and reference vocabulary.
    cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    original = json.loads((ROOT / "pretrained/config.json").read_text(encoding="utf-8"))
    chars = cfg["charset"]
    vocab = (directory / "vocab.txt").read_text(encoding="utf-8").split("\n")
    # Reject configs that differ from the trained CTC mapping.
    if (cfg["blank"] != 0 or chars != original["charset"] + list("÷…→−")
            or len(set(chars)) != 245 or (cfg["height"], cfg["max_width"]) != (64, 1800)
            or vocab != ["<CTC_BLANK>", *chars, ""]):
        raise ValueError("The configuration and vocabulary must match the trained CTC mapping.")
    # Build CRNN and load safetensors weights.
    model = CRNN(len(chars) + 1)
    # The published .pth filename retains the original safetensors binary format.
    model.load_state_dict(load_file(str(directory / CHECKPOINT_NAME)), strict=True)
    return model.to(device).eval(), chars


# Compute resized width preserving aspect ratio at height 64.
def line_width(width, height):
    return min(1800, max(16, round(width * 64 / height)))

# Load and preprocess one image as a normalized tensor.
def line_tensor(path):
    # Grayscale, resize and normalize to [0, 1].
    with Image.open(path) as image:
        gray = image.convert("L")
        width = line_width(*gray.size)
        resized = gray.resize((width, 64), Image.Resampling.BILINEAR)
    return torch.from_numpy(np.asarray(resized, dtype=np.float32) / 255.0).unsqueeze(0)

# Run greedy CTC decoding on one line image.
@torch.inference_mode()
def predict(path, model, chars, device):
    scores = model(line_tensor(path).unsqueeze(0).to(device))
    return greedy(scores[:, 0].cpu().numpy(), chars)

# High-level recognizer with device selection.
class Recognizer:
    # Configure device and load model.
    def __init__(self, model_dir=None, repo_id=HF_REPO_ID, revision="main", device="auto"):
        if device not in ("auto", "cpu", "cuda"):
            raise ValueError("Choose auto, cpu or cuda.")
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        if self.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable.")
        self.model, self.chars = load_model(self.device, resolve_model(model_dir, repo_id, revision))

    # Recognize an image path and wrap image errors.
    def __call__(self, image_path):
        try:
            return predict(image_path, self.model, self.chars, self.device)
        except (OSError, Image.DecompressionBombError) as error:
            raise ValueError(f"Could not read image {image_path}: {error}") from error


# CLI entry point.
def main():
    # Parse arguments and configure UTF-8 stdout.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    location = parser.add_mutually_exclusive_group()
    location.add_argument("--model-dir", type=Path)
    location.add_argument("--repo-id", default=HF_REPO_ID)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    # Run recognition and report errors.
    try:
        print(Recognizer(args.model_dir, args.repo_id, args.revision, args.device)(args.image))
    except Exception as error:
        parser.exit(2, f"Recognition failed: {error}\n")


# Run CLI when executed directly.
if __name__ == "__main__":
    main()
