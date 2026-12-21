"""The app calls this registry for availability, loading and prediction."""
from dataclasses import dataclass
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from threading import Lock

from config import BASELINE_DIR, CRNN_DIR, MODELS, NETRA_FT_DIR, PADDLEOCR_VL_DIR
from .netra_ft import FILE_SIZES as NETRA_FT_FILES
from .result import PredictionResult
from utils.model_download import local_mode

RECOGNITION_LOCK = Lock()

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

    def backend(self):
        return import_module(f"inference.{self.adapter}")

    def availability(self):
        if self.blocked:
            return False, self.backend().REASON
        if local_mode():
            missing = [name for name in self.files if not (self.directory / name).is_file()]
            if missing:
                return False, f"Missing {', '.join(missing)} in {self.directory}"
        missing = [name for name in self.dependencies if find_spec(name) is None]
        if missing:
            return False, f"Install {', '.join(missing)} in the app environment."
        return self.backend().availability()

    def load(self):
        available, message = self.availability()
        if not available:
            raise RuntimeError(message)
        return self.backend().load_model()

    def predict(self, image, loaded):
        result = self.backend().predict(image, loaded)
        if not isinstance(result, PredictionResult):
            raise TypeError("OCR adapters must return PredictionResult.")
        return result

    def predict_upload(self, image, data, loaded):
        return self.predict(data if self.uses_upload_bytes else image, loaded)

CRNN_FILES = ("khmer_ocr.py", "config.json", "model.safetensors")
CRNN_DEPS = ("torch", "safetensors", "numpy")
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
