"""Single-line greedy recognition using the author's architecture and vocabulary."""
import importlib.util
import json
from hashlib import file_digest
from time import perf_counter
from .profiling import phase
from .result import PredictionResult

from config import CRNN_DIR, DEVICE
from utils.model_download import local_mode, resolve_model, source_status

FILES = ("config.json", "model.safetensors")

def availability():
    if not (CRNN_DIR / "khmer_ocr.py").is_file():
        return False, "Missing bundled CRNN architecture khmer_ocr.py."
    return source_status("crnn", CRNN_DIR, FILES if local_mode() else (*FILES, "vocab.txt"))


def load_crnn(directory):
    import torch
    from safetensors.torch import load_file

    source = CRNN_DIR / "khmer_ocr.py"
    spec = importlib.util.spec_from_file_location("ocr_crnn_author", source)
    author = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(author)
    cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    chars = cfg["charset"]
    if cfg["blank"] != 0 or len(set(chars)) != len(chars):
        raise ValueError("Invalid CRNN vocabulary or CTC blank. Expected the author's blank index 0.")
    if (cfg["height"], cfg["max_width"]) != (64, 1800):
        raise ValueError("Expected the evaluated CRNN preprocessing dimensions (64, 1800).")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if DEVICE == "auto" else DEVICE
    model = author.CRNN(len(chars) + 1)
    with phase("CRNN checkpoint load"):
        model.load_state_dict(load_file(str(directory / "model.safetensors")), strict=True)
    return model.to(device).eval(), cfg, author.greedy, device

def load_model():
    from PIL import Image

    directory = resolve_model("crnn", CRNN_DIR, FILES if local_mode() else (*FILES, "vocab.txt"))
    if not local_mode():
        cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        if (directory / "vocab.txt").read_text(encoding="utf-8").split("\n") != ["<CTC_BLANK>", *cfg["charset"], ""]:
            raise ValueError("The CRNN vocabulary does not match the checkpoint configuration.")
        with (directory / "model.safetensors").open("rb") as file:
            if file_digest(file, "sha256").hexdigest() != "d856a25d284ab8e6dbec45ab900bc66acc2a44642195bfac2f3ab25062eb4a81":
                raise ValueError("The downloaded CRNN checkpoint does not match Experiment 2.")
    loaded = load_crnn(directory)
    with phase("CRNN warm-up"):
        predict(Image.new("L", (256, 64), 255), loaded)
    return loaded

def predict(image, loaded):
    import numpy as np
    import torch
    from PIL import Image

    model, cfg, greedy, device = loaded
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    start = perf_counter()
    gray = image.convert("L")
    width, height = gray.size
    resized_width = min(cfg["max_width"], max(16, round(width * cfg["height"] / height)))
    resized = gray.resize((resized_width, cfg["height"]), Image.Resampling.BILINEAR)
    tensor = torch.from_numpy(np.asarray(resized, dtype=np.float32) / 255.0)[None, None]
    with torch.inference_mode():
        logits = model(tensor.to(device))[:, 0].float().cpu().numpy()
    text = greedy(logits, cfg["charset"])
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    return PredictionResult(text, perf_counter() - start)
