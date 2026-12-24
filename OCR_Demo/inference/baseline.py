"""Persistent official Netra recognizer in its isolated Windows environment."""
import io

from config import NETRA_PYTHON
from .profiling import phase
from .result import PredictionResult
from .worker import Worker, serve

VERSION = "1.1.0"
BEAM_WIDTH = 3
DECODER = "ar"


def availability():
    if not NETRA_PYTHON.is_file():
        return False, "Set up the isolated Netra environment using the README."
    return True, "Available · first recognition may download pretrained weights"


def load_model():
    ready, message = availability()
    if not ready:
        raise RuntimeError(message)
    return Worker(NETRA_PYTHON, "inference.baseline")


def predict(image, model):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return PredictionResult(**model.request(buffer.getvalue()))


def initialize():
    from importlib.metadata import version
    from time import perf_counter
    from PIL import Image
    import torch

    if version("netra-ocr") != VERSION:
        raise RuntimeError(f"Install netra-ocr=={VERSION} for autoregressive beam decoding.")
    from netra_ocr.recognition.recognize_text import _get_predictor

    with phase("Netra baseline predictor construction and weight load"):
        predictor = _get_predictor(decoder=DECODER)
    device = predictor.device
    with phase("Netra baseline warm-up"):
        predictor.predict(Image.new("L", (256, 64), 255), beam_width=BEAM_WIDTH)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def recognize(payload):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = perf_counter()
        with Image.open(io.BytesIO(payload)) as image:
            text = predictor.predict(image, beam_width=BEAM_WIDTH)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        result = PredictionResult(text, perf_counter() - start)
        return {"text": result.text, "recognition_seconds": result.recognition_seconds}

    return recognize


if __name__ == "__main__":
    serve(initialize)
