"""Persistent official Netra recognizer in its isolated Windows environment."""
# Standard library buffer used to encode images as PNG.
import io

# Project config and shared inference helpers.
from config import NETRA_PYTHON
from .result import PredictionResult
from .worker import Worker, serve

# Netra package version and decoding settings.
VERSION = "1.1.0"
BEAM_WIDTH = 3
DECODER = "ar"


# Report whether the isolated Netra Python environment is ready.
def availability():
    # Missing isolated interpreter requires setup.
    if not NETRA_PYTHON.is_file():
        return False, "Set up the isolated Netra environment using the README."
    return True, "Available · first recognition may download pretrained weights"


# Start the persistent Netra worker process.
def load_model():
    ready, message = availability()
    # Abort when the environment is incomplete.
    if not ready:
        raise RuntimeError(message)
    return Worker(NETRA_PYTHON, "inference.baseline")


# Encode one image and request recognition from the worker.
def predict(image, model):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return PredictionResult(**model.request(buffer.getvalue()))


# Worker entry point: validate Netra and return the recognition callback.
def initialize():
    from importlib.metadata import version
    from time import perf_counter
    from PIL import Image
    import torch

    # Require the pinned Netra-OCR package version.
    if version("netra-ocr") != VERSION:
        raise RuntimeError(f"Install netra-ocr=={VERSION} for autoregressive beam decoding.")
    from netra_ocr.recognition.recognize_text import _get_predictor

    # Load predictor and run a warm-up pass.
    predictor = _get_predictor(decoder=DECODER)
    device = predictor.device
    predictor.predict(Image.new("L", (256, 64), 255), beam_width=BEAM_WIDTH)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    # Decode one PNG payload and return text with timing metadata.
    def recognize(payload):
        # Synchronize GPU work before timing.
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = perf_counter()
        # Open bytes and run beam-search recognition.
        with Image.open(io.BytesIO(payload)) as image:
            text = predictor.predict(image, beam_width=BEAM_WIDTH)
        # Synchronize GPU work before recording duration.
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        result = PredictionResult(text, perf_counter() - start)
        return {"text": result.text, "recognition_seconds": result.recognition_seconds}

    return recognize


# Run as a persistent worker when invoked as a module.
if __name__ == "__main__":
    serve(initialize)
