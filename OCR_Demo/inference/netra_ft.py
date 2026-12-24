"""CPU recognition with the local Gold + Public fine-tuned Netra bundle."""

from hashlib import file_digest
from importlib.metadata import PackageNotFoundError, version
import io
import json
import os
from pathlib import Path
import sys
from time import perf_counter

from config import NETRA_FT_DIR, NETRA_FT_PYTHON
from .profiling import phase
from .result import PredictionResult
from .worker import Worker, serve
from utils.model_download import resolve_model, source_status

VERSION = "1.4.0"
MODEL_NAME = "netra_ft_all-recognition"
FILE_SIZES = {
    "netra-model.json": 1175,
    "encoder.onnx": 54_409_714,
    "decoder_step.onnx": 26_320_161,
    "vocab.json": 43_726,
}


def verify_bundle(directory):
    for name, size in FILE_SIZES.items():
        path = directory / name
        if not path.is_file():
            raise ValueError(f"Missing Netra-OCR fine-tuned bundle file: {path}")
        if path.stat().st_size != size:
            raise ValueError(f"Unexpected size for {name}. Expected {size:,} bytes.")
    manifest = json.loads((directory / "netra-model.json").read_text(encoding="utf-8"))
    if (
        not isinstance(manifest, dict)
        or manifest.get("format") != "netra-bundle"
        or manifest.get("format_version") != 1
        or manifest.get("name") != MODEL_NAME
        or manifest.get("task") != "text-recognition"
        or manifest.get("graphs") != {"encoder": "encoder.onnx", "decoder_step": "decoder_step.onnx"}
    ):
        raise ValueError(f"Incompatible bundle. Expected {MODEL_NAME} with the supplied ONNX graphs.")
    components = manifest["components"]
    if (components["tokenizer"].get("vocab") != "vocab.json"
            or components["decoder"].get("type") != "kv-cache"):
        raise ValueError("Expected the local vocabulary and greedy KV-cache decoder.")

    for name in ("encoder.onnx", "decoder_step.onnx", "vocab.json"):
        with (directory / name).open("rb") as file:
            digest = file_digest(file, "sha256").hexdigest()
        if manifest["files"].get(name) != digest:
            raise ValueError(f"SHA-256 verification failed for {name}.")


def availability():
    packages = NETRA_FT_PYTHON.parent.parent / "Lib" / "site-packages"
    if not NETRA_FT_PYTHON.is_file() or not (packages / f"netra_ocr-{VERSION}.dist-info").is_dir():
        return False, f"Install Netra-OCR {VERSION} in .venv-netra-ft using the README."
    if not (packages / "onnxruntime").is_dir():
        return False, "Install ONNX Runtime CPU using requirements-netra-ft.txt."
    return source_status("netra_ft", NETRA_FT_DIR, FILE_SIZES)


def load_model():
    directory = resolve_model("netra_ft", NETRA_FT_DIR, FILE_SIZES)
    return Worker(NETRA_FT_PYTHON, "inference.netra_ft",
                  env=dict(os.environ, OCR_NETRA_FT_BUNDLE=str(directory)))


def predict(image_bytes, worker):
    return PredictionResult(**worker.request(image_bytes))


def initialize():
    try:
        if version("netra-ocr") != VERSION:
            raise RuntimeError(f"Fine-tuned Netra-OCR requires netra-ocr=={VERSION}.")
        from PIL import Image, UnidentifiedImageError
        from netra_ocr.inference import Recognizer
        from netra_ocr.inference.recognizer import GreedyDecoder
        import onnxruntime
    except (ImportError, PackageNotFoundError) as error:
        raise RuntimeError(f"Install requirements-netra-ft.txt in .venv-netra-ft: {error}") from error

    directory = Path(os.environ.get("OCR_NETRA_FT_BUNDLE", NETRA_FT_DIR))
    verify_bundle(directory)
    recognizer = Recognizer(str(directory), device="cpu")
    providers = [session.session.get_providers() for session in (recognizer.encoder, recognizer.step)]
    if providers != [["CPUExecutionProvider"], ["CPUExecutionProvider"]] or not isinstance(
        recognizer.decoder, GreedyDecoder
    ):
        raise RuntimeError(f"Expected CPU-only ONNX sessions and greedy decoding. Providers: {providers}")
    with phase("Netra FT warm-up"):
        recognizer(Image.new("RGB", (256, 48), "white"))
    print(f"{MODEL_NAME} ready · Netra {VERSION} · ONNX Runtime {onnxruntime.__version__} "
          f"· CPUExecutionProvider · GreedyDecoder", file=sys.stderr, flush=True)

    def recognize(payload):
        try:
            with Image.open(io.BytesIO(payload)) as image:
                if image.format not in {"PNG", "JPEG"}:
                    raise ValueError("Fine-tuned Netra-OCR expects a PNG or JPEG image.")
                image.load()
                start = perf_counter()
                text = recognizer(image.convert("RGB")).text
                seconds = perf_counter() - start
        except (UnidentifiedImageError, OSError) as error:
            raise ValueError(f"Could not decode the uploaded image: {error}") from error
        return {"text": text, "recognition_seconds": seconds}

    return recognize


if __name__ == "__main__":
    serve(initialize)
