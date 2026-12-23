"""Stage 10 line recognition using the original Paddle checkpoint."""
# Standard library helpers for hashing, loading, processes and text normalization.
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import unicodedata
from time import perf_counter
from typing import NamedTuple

# Project config and shared inference helpers.
from config import MODELS, ROOT
from .result import PredictionResult
from .worker import Worker, serve
from utils.model_download import resolve_model, source_status

# Required Stage 10 bundle files.
FILES = ("architecture.json", "model.pdparams", "selection.json", "long_line.patch",
         "khmer_dict.txt", "language_model.json", "reverse_language_model.json",
         "word_prior.json", "neural_lm.py", "neural_lm.pt")

# Bundle, runtime, source checkout and pinned revision locations.
DIRECTORY = Path(os.environ.get("OCR_PP_BUNDLE", MODELS / "pp_ocrv5"))
PYTHON = Path(os.environ.get("PPOCR_PYTHON") or ROOT / ".venv-paddle/Scripts/python.exe")
SOURCE = Path(os.environ.get("PPOCR_SOURCE") or ROOT / ".paddleocr-source")
COMMIT = "c2b0390d9a89ee76148be5c9d758a028527214d4"

# Loaded Stage 10 pair: worker process plus decoder state.
class Stage10(NamedTuple):
    worker: Worker
    decoder: tuple

    # Expose whether the worker process is still running.
    @property
    def alive(self):
        return self.worker.alive

    # Shut down the worker process.
    def close(self):
        self.worker.close()


# Report whether the runtime, source checkout and bundle files are ready.
def availability():
    if not PYTHON.is_file() or not (SOURCE / "ppocr").is_dir():
        return False, "Install the Stage 10 runtime and v3.3.0 source using the README."
    # Check Paddle installation unless a custom interpreter was supplied.
    if not (PYTHON.parent.parent / "Lib/site-packages/paddle").is_dir() and not os.getenv("PPOCR_PYTHON"):
        return False, "PaddlePaddle 3.3.0 is missing from the Stage 10 environment."
    return source_status("pp_ocrv5", DIRECTORY, FILES)


# Resolve artifacts and build the decoder state around a worker.
def load_model():
    ready, message = availability()
    # Abort when prerequisites are missing.
    if not ready:
        raise RuntimeError(message)
    from .pp_ocrv5_decoder import CharacterLM, words

    directory = resolve_model("pp_ocrv5", DIRECTORY, FILES)
    selection = verify_artifacts(directory)
    chars = ["blank"] + (directory / "khmer_dict.txt").read_text(encoding="utf-8").splitlines() + [" "]
    # Create forward/reverse character LMs and validate their order.
    forward = CharacterLM(read("language_model.json", directory), chars[1:])
    reverse = CharacterLM(read("reverse_language_model.json", directory), chars[1:])
    if forward.order != selection["spec"]["order"] or reverse.order != selection["spec"]["order"]:
        raise ValueError("Statistical LM order differs from selection")
    # Dynamically load and warm up the neural LM module.
    module_spec = importlib.util.spec_from_file_location("stage10_neural_lm", directory / "neural_lm.py")
    neural = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(neural)
    models, ids = neural.load(directory / "neural_lm.pt")
    neural.scores(["ក"], models, ids, batch=128)
    words("ក")
    decoder = (selection["spec"], chars, forward, reverse, read("word_prior.json", directory)["unigram"],
               neural, models, ids)
    return Stage10(Worker(PYTHON, "inference.pp_ocrv5", env=dict(os.environ, OCR_PP_BUNDLE=str(directory))), decoder)


# Run the worker and score/rerank CTC candidates into final text.
def predict(image_bytes, loaded):
    import logging
    import numpy as np
    from .pp_ocrv5_decoder import candidates, rerank

    spec, chars, forward, reverse, unigrams, neural, models, ids = loaded.decoder
    response = loaded.worker.request(image_bytes)
    probabilities = np.asarray(response["probabilities"], dtype=np.float32)
    start = perf_counter()
    # Generate CTC n-best candidates using the forward LM.
    pool = candidates(probabilities, chars, spec, forward)
    # Score candidates with the bidirectional GRU model.
    scores = neural.scores([row[0] for row in pool], models, ids, batch=128)
    if scores.shape != (len(pool), 2) or not np.isfinite(scores).all():
        raise ValueError("Invalid bidirectional GRU scores")
    # Rerank with reverse LM, word prior and neural scores.
    ranked = rerank(pool, len(probabilities), spec, reverse, unigrams, scores)
    text = unicodedata.normalize("NFC", ranked[0][1]).replace("\u200b", "")
    seconds = response["recognition_seconds"] + (perf_counter() - start)
    logging.getLogger(__name__).info("CTC %s, GRU %s, winning terms %s",
                                    probabilities.shape, scores.shape, ranked[0][2])
    return PredictionResult(text, seconds)


# Read a JSON file from the bundle directory.
def read(name, directory=DIRECTORY):
    return json.loads((directory / name).read_text(encoding="utf-8"))


# Validate the pinned PaddleOCR checkout and apply the long-line patch.
def verify_source():
    # Run git in the source checkout and capture output.
    def git(*args):
        return subprocess.run(["git", "-C", str(SOURCE), *args], capture_output=True, text=True)
    head = git("rev-parse", "HEAD")
    # Ensure the checkout matches the pinned commit.
    if head.returncode or head.stdout.strip() != COMMIT:
        raise RuntimeError("Expected the pinned PaddleOCR v3.3.0 checkout.")
    patch = str(DIRECTORY / "long_line.patch")
    # Apply the patch if it is not already present.
    if git("apply", "--reverse", "--check", patch).returncode:
        result = git("apply", "--check", patch)
        if result.returncode:
            raise RuntimeError("Incompatible long-line patch: " + result.stderr)
        result = git("apply", patch)
        if result.returncode:
            raise RuntimeError("Could not apply long-line patch: " + result.stderr)
    # Confirm the patch is the only source change.
    if git("apply", "--reverse", "--check", patch).returncode:
        raise RuntimeError("Long-line patch verification failed.")
    if git("diff", "--name-only", "HEAD", "--", "ppocr").stdout.splitlines() != [
        "ppocr/modeling/backbones/rec_lcnetv3.py"
    ]:
        raise RuntimeError("Unexpected modifications in PaddleOCR source.")
    sys.path.insert(0, str(SOURCE))


# Decode and normalize the input image into a padded model tensor.
def prepare(payload, width, stretch):
    import cv2
    import numpy as np

    im = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    # Reject undecodable image bytes.
    if im is None:
        raise ValueError("OpenCV could not decode the image.")
    h, w = im.shape[:2]
    used = min(width, max(1, math.ceil(48 * (w / float(h)) * stretch)))
    # Resize, normalize to [-1, 1] and transpose to CHW.
    resized = cv2.resize(im, (used, 48)).astype("float32").transpose(2, 0, 1) / 255
    resized -= 0.5
    resized /= 0.5
    # Pad to the configured width and return the width ratio.
    x = np.zeros((1, 3, 48, width), dtype=np.float32)
    x[0, :, :, :used] = resized
    return x, np.float32(used / width)


# Verify bundle hashes and Stage 10 selection metadata.
def verify_artifacts(directory=DIRECTORY):
    selection = read("selection.json", directory)
    files = {"weights": "model.pdparams", "language_model": "language_model.json",
             "reverse_language_model": "reverse_language_model.json", "word_prior": "word_prior.json",
             "neural_lm": "neural_lm.pt", "neural_code": "neural_lm.py"}
    # Check SHA-256 hashes for every tracked artifact.
    for key, file in files.items():
        with (directory / file).open("rb") as handle:
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
        if actual != selection[key + "_sha256"]:
            raise ValueError(f"Stage 10 hash mismatch: {file}")
    spec = selection["spec"]
    # Validate the selected Stage 10 configuration.
    if selection["stage"] != "stage10_neural_bidirectional" or any(spec[k] for k in ("oov", "charlex", "word_lm")):
        raise ValueError("Unexpected Stage 10 configuration")
    architecture = read("architecture.json", directory)
    # Confirm the saved architecture matches the selection.
    if architecture != selection["architecture"]:
        raise ValueError("Architecture differs from selected configuration")
    return selection


# Worker entry point: build the Paddle model and return callback.
def initialize():
    import cv2
    import numpy as np
    import paddle

    verify_source()
    from ppocr.modeling.architectures import build_model
    from ppocr.postprocess.rec_postprocess import CTCLabelDecode

    selection = verify_artifacts()
    spec = selection["spec"]
    architecture = selection["architecture"]
    dictionary = DIRECTORY / "khmer_dict.txt"
    # Build the CTC vocabulary decoder and validate its size/order.
    decoder = CTCLabelDecode(character_dict_path=str(dictionary), use_space_char=True)
    chars = decoder.character
    if len(chars) != 184 or chars != ["blank"] + dictionary.read_text(encoding="utf-8").splitlines() + [" "]:
        raise ValueError("CTC vocabulary mismatch")
    architecture["Head"]["out_channels_list"] = dict(CTCLabelDecode=184, SARLabelDecode=186, NRTRLabelDecode=187)
    device = os.getenv("PPOCR_DEVICE", "cpu")
    paddle.set_device(device)
    model = build_model(architecture)
    saved = paddle.load(str(DIRECTORY / "model.pdparams"))
    state = model.state_dict()
    # Reconcile checkpoint keys and shapes before loading.
    missing = sorted(state.keys() - saved.keys())
    unexpected = sorted(saved.keys() - state.keys())
    mismatched = [(key, tuple(state[key].shape), tuple(saved[key].shape)) for key in state.keys() & saved.keys()
                  if tuple(state[key].shape) != tuple(saved[key].shape)]
    if missing or unexpected or mismatched:
        raise ValueError(f"Checkpoint mismatch. Missing {missing}; unexpected {unexpected}; shapes {mismatched}")
    model.set_state_dict(saved)
    model.eval()
    # Synchronize CUDA work when running on GPU.
    def synchronize():
        if device.startswith("gpu"):
            paddle.device.cuda.synchronize()

    # Run preprocessing and model inference for one image payload.
    def recognize(payload):
        synchronize()
        start = perf_counter()
        array, _ = prepare(payload, spec["width"], spec["stretch"])
        with paddle.no_grad():
            probs = model(paddle.to_tensor(array)).numpy()
        synchronize()
        seconds = perf_counter() - start
        # Validate probability tensor shape, range and normalization.
        if (probs.ndim != 3 or probs.shape[0] != 1 or probs.shape[2] != 184
                or not np.isfinite(probs).all() or (probs < 0).any()
                or not np.allclose(probs.sum(axis=-1), 1, atol=2e-3)):
            raise ValueError("Expected finite eval-mode CTC probabilities")
        return {"probabilities": probs[0].tolist(), "recognition_seconds": seconds}

    # Encode and run a synthetic warm-up image.
    ok, warmup = cv2.imencode(".png", np.full((48, 256, 3), 255, dtype=np.uint8))
    if not ok:
        raise RuntimeError("Could not encode Stage 10 warm-up image.")
    recognize(warmup.tobytes())
    return recognize


# Run as a persistent worker when invoked as a module.
if __name__ == "__main__":
    serve(initialize)
