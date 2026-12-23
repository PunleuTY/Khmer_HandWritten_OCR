"""Single-line greedy recognition using the author's architecture and vocabulary."""
# Standard library utilities for loading the bundled architecture and checking artifacts.
import importlib.util
import json
from hashlib import file_digest
from time import perf_counter
from .result import PredictionResult

# Runtime configuration and model download helpers.
from config import CRNN_DIR, DEVICE
from utils.model_download import local_mode, resolve_model, source_status

# Required checkpoint files; downloaded mode also needs vocab.txt.
FILES = ("config.json", "model.safetensors")

# Check whether the bundled CRNN architecture and model files are available.
def availability():
    if not (CRNN_DIR / "khmer_ocr.py").is_file():
        return False, "Missing bundled CRNN architecture khmer_ocr.py."
    return source_status("crnn", CRNN_DIR, FILES if local_mode() else (*FILES, "vocab.txt"))


# Load the author's CRNN module and checkpoint from a model directory.
def load_crnn(directory):
    import torch
    from safetensors.torch import load_file

    # Import khmer_ocr.py directly from the bundled path.
    source = CRNN_DIR / "khmer_ocr.py"
    spec = importlib.util.spec_from_file_location("ocr_crnn_author", source)
    author = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(author)
    cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    chars = cfg["charset"]
    # Validate the vocabulary and CTC blank layout.
    if cfg["blank"] != 0 or len(set(chars)) != len(chars):
        raise ValueError("Invalid CRNN vocabulary or CTC blank. Expected the author's blank index 0.")
    # Validate the expected preprocessing dimensions.
    if (cfg["height"], cfg["max_width"]) != (64, 1800):
        raise ValueError("Expected the evaluated CRNN preprocessing dimensions (64, 1800).")
    # Choose the configured or auto-detected device.
    device = ("cuda" if torch.cuda.is_available() else "cpu") if DEVICE == "auto" else DEVICE
    model = author.CRNN(len(chars) + 1)
    model.load_state_dict(load_file(str(directory / "model.safetensors")), strict=True)
    return model.to(device).eval(), cfg, author.greedy, device

# Resolve, verify and warm up the CRNN model.
def load_model():
    from PIL import Image

    directory = resolve_model("crnn", CRNN_DIR, FILES if local_mode() else (*FILES, "vocab.txt"))
    # Verify downloaded vocabulary and checkpoint integrity.
    if not local_mode():
        cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        if (directory / "vocab.txt").read_text(encoding="utf-8").split("\n") != ["<CTC_BLANK>", *cfg["charset"], ""]:
            raise ValueError("The CRNN vocabulary does not match the checkpoint configuration.")
        with (directory / "model.safetensors").open("rb") as file:
            if file_digest(file, "sha256").hexdigest() != "d856a25d284ab8e6dbec45ab900bc66acc2a44642195bfac2f3ab25062eb4a81":
                raise ValueError("The downloaded CRNN checkpoint does not match Experiment 2.")
    loaded = load_crnn(directory)
    # Warm up once before serving requests.
    predict(Image.new("L", (256, 64), 255), loaded)
    return loaded

# Preprocess one image and decode a single text line.
def predict(image, loaded):
    import numpy as np
    import torch
    from PIL import Image

    model, cfg, greedy, device = loaded
    # Synchronize GPU work before timing.
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    start = perf_counter()
    gray = image.convert("L")
    width, height = gray.size
    # Resize preserving aspect ratio up to the configured width.
    resized_width = min(cfg["max_width"], max(16, round(width * cfg["height"] / height)))
    resized = gray.resize((resized_width, cfg["height"]), Image.Resampling.BILINEAR)
    tensor = torch.from_numpy(np.asarray(resized, dtype=np.float32) / 255.0)[None, None]
    # Run inference and greedy CTC decoding.
    with torch.inference_mode():
        logits = model(tensor.to(device))[:, 0].float().cpu().numpy()
    text = greedy(logits, cfg["charset"])
    # Synchronize GPU work before recording duration.
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    return PredictionResult(text, perf_counter() - start)
