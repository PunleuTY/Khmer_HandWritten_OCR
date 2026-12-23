"""The app calls this registry for availability, loading and prediction."""
# Standard library helpers for dataclasses, dynamic imports and locking.
from dataclasses import dataclass
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from threading import Lock

# Project config and shared model metadata.
from config import BASELINE_DIR, CRNN_DIR, MODELS, NETRA_FT_DIR, PADDLEOCR_VL_DIR
from .netra_ft import FILE_SIZES as NETRA_FT_FILES
from .result import PredictionResult
from utils.model_download import local_mode

# Serializes recognition calls across adapters.
RECOGNITION_LOCK = Lock()

# Immutable registry entry describing one OCR model and its adapter.
@dataclass(frozen=True)
class OCRModel:
    name: str
    framework: str
    directory: Path
    files: tuple[str, ...]
    adapter: str
    dependencies: tuple[str, ...] = ()
    blocked: bool = False
    uses_upload_bytes: bool = False

    # Import and return the adapter module for this model.
    def backend(self):
        return import_module(f"inference.{self.adapter}")

    # Check blocked state, local files, dependencies and adapter availability.
    def availability(self):
        # Blocked placeholders report their configured reason.
        if self.blocked:
            return False, self.backend().REASON
        # In local mode, verify required bundle files exist.
        if local_mode():
            missing = [name for name in self.files if not (self.directory / name).is_file()]
            if missing:
                return False, f"Missing {', '.join(missing)} in {self.directory}"
        # Verify Python dependencies are importable.
        missing = [name for name in self.dependencies if find_spec(name) is None]
        if missing:
            return False, f"Install {', '.join(missing)} in the app environment."
        return self.backend().availability()

    # Ensure availability and load the model via its adapter.
    def load(self):
        available, message = self.availability()
        if not available:
            raise RuntimeError(message)
        return self.backend().load_model()

    # Run prediction and validate the adapter result type.
    def predict(self, image, loaded):
        result = self.backend().predict(image, loaded)
        if not isinstance(result, PredictionResult):
            raise TypeError("OCR adapters must return PredictionResult.")
        return result

    # Choose raw upload bytes or the prepared image for prediction.
    def predict_upload(self, image, data, loaded):
        return self.predict(data if self.uses_upload_bytes else image, loaded)

# Shared CRNN file and dependency lists.
CRNN_FILES = ("khmer_ocr.py", "config.json", "model.safetensors")
CRNN_DEPS = ("torch", "safetensors", "numpy")
# Lookup table of all supported models by adapter ID.
MODELS_BY_ID = {
    "baseline": OCRModel("Netra-OCR (Zero-shot Baseline)", "Netra-OCR / PyTorch",
                         BASELINE_DIR, (), "baseline"),
    "crnn": OCRModel("CRNN (Fine-tuned)", "PyTorch", CRNN_DIR, CRNN_FILES, "crnn", CRNN_DEPS),
    "tesseract": OCRModel("Tesseract (Fine-tuned)", "Tesseract 5", MODELS / "tesseract",
                          ("khm_handwriting.traineddata", "summary.json"), "tesseract"),
    "pp_ocrv5": OCRModel("PP-OCRv5 (Fine Tuned)", "PaddlePaddle / PyTorch", MODELS / "pp_ocrv5",
                         ("architecture.json", "model.pdparams", "selection.json", "long_line.patch",
                          "khmer_dict.txt", "language_model.json", "reverse_language_model.json",
                          "word_prior.json", "neural_lm.py", "neural_lm.pt"), "pp_ocrv5",
                         uses_upload_bytes=True),
    "model_5": OCRModel("PaddleOCR-VL (LoRA Fine-tuned)", "PyTorch / Transformers / PEFT",
                         PADDLEOCR_VL_DIR, (), "paddleocr_vl", uses_upload_bytes=True),
    "netra_ft": OCRModel("Netra-OCR (Fine-tuned)", "ONNX Runtime / CPU", NETRA_FT_DIR,
                        tuple(NETRA_FT_FILES), "netra_ft", uses_upload_bytes=True),
}
