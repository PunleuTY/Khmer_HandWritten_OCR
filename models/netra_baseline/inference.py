"""Recognize one cropped handwritten line using the evaluated Netra baseline."""

# Standard-library imports.
import argparse
from functools import lru_cache
from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path
import sys

# Third-party image import.
from PIL import Image

# Expected model identity and checksums.
MODEL_IDENTITY = {
    "netra_ocr": "1.1.0",
    "repository": "Darayut/khmer-text-recognition",
    "revision": "3c29a40302ee5d6baaf97b50c75ca0421683cd8b",
    "checkpoint": "khmerocr_cluster_ar.pth",
    "checkpoint_sha256": "ca47dd49dd72c34585f3d91576ac07bdcde0d87739500426af80df9eecd9a8bf",
    "vocab_sha256": "d55b8578e66dd4069f3abdaf01d0993f8526587dbebec78dcbcd15c514a6268b",
    "decoder": "ar",
    "beam_width": 3,
    "task": "text-recognition"
}


# Compute a file's SHA-256 digest.
def sha256(path):
    with Path(path).open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


# Load and verify the pinned pretrained Netra model.
@lru_cache(maxsize=1)
def load_pretrained():
    import torch
    from huggingface_hub import hf_hub_download
    from netra_ocr.recognition.recognize_text import (
        DEFAULT_MODEL_REPO, DEFAULT_VOCAB_PATH, DECODER_FILENAMES, _get_predictor,
    )

    spec = MODEL_IDENTITY
    # Check runtime version and decoder identity.
    if (version("netra-ocr"), DEFAULT_MODEL_REPO, DECODER_FILENAMES.get(spec["decoder"])) != (
        spec["netra_ocr"], spec["repository"], spec["checkpoint"],
    ):
        raise RuntimeError("Install the evaluated Netra-OCR 1.1.0 runtime from requirements-netra.txt.")
    checkpoint = hf_hub_download(repo_id=DEFAULT_MODEL_REPO, filename=spec["checkpoint"],
                                 revision=spec["revision"])
    # Verify checkpoint and vocabulary checksums.
    if sha256(checkpoint) != spec["checkpoint_sha256"] or sha256(DEFAULT_VOCAB_PATH) != spec["vocab_sha256"]:
        raise RuntimeError("The official checkpoint or bundled vocabulary checksum does not match.")
    predictor = _get_predictor(model_path=checkpoint, decoder=spec["decoder"])
    device = str(predictor.device)
    metadata = dict(spec, device=device, torch=str(torch.__version__), pillow=version("pillow"),
                    device_name=torch.cuda.get_device_name(predictor.device) if device.startswith("cuda") else "CPU")
    return predictor, metadata


# Recognize one image with the baseline predictor.
def recognize(image_path):
    """Read a path and return raw AR beam-3 output, propagating recognition errors."""
    with Image.open(Path(image_path)) as image:
        predictor, _ = load_pretrained()
        text = predictor.predict(image, beam_width=MODEL_IDENTITY["beam_width"])
    if not isinstance(text, str):
        raise RuntimeError("Netra-OCR did not return text.")
    return text


# CLI entry point.
def main():
    # Parse arguments and configure output encoding.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    # Run recognition and report errors.
    try:
        print(recognize(args.image))
    except Exception as error:
        parser.exit(2, f"Netra-OCR recognition failed: {error}\n")


# Run CLI when executed directly.
if __name__ == "__main__":
    main()
