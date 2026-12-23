"""Run the custom Tesseract 5 LSTM language package."""
# Standard library helpers for JSON, native bindings, temp files and CLI calls.
import json
import ctypes as c
import atexit
import io
import logging
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

# Project config and shared inference helpers.
from config import MODELS, TESSERACT_EXE
from .result import PredictionResult
from utils.model_download import resolve_model, source_status

# Explains why CLI timing is not recorded separately.
TIMING_UNAVAILABLE_REASON = "The Tesseract CLI does not expose engine initialization separately from recognition."

# Bundle location, language name and required files.
DIRECTORY = MODELS / "tesseract"
LANGUAGE = "khm_handwriting"
FILES = (f"{LANGUAGE}.traineddata", "summary.json")
logger = logging.getLogger(__name__)


# Tesseract C API wrapper bound to the local Windows distribution.
class NativeEngine:
    """Use the C API from the same Windows distribution as the CLI."""

    # Bind native functions, initialize the engine and warm up.
    def __init__(self, binary, psm, directory=DIRECTORY):
        from PIL import Image

        folder = Path(binary).resolve().parent
        with os.add_dll_directory(str(folder)):
            api = c.CDLL(str(folder / "libtesseract-5.dll"))
            lept = c.CDLL(str(folder / "libleptonica-6.dll"))

        # Configure a native function's return and argument types.
        def bind(library, name, result, *args):
            fn = getattr(library, name)
            fn.restype = result
            fn.argtypes = args
            return fn

        ptr, string, integer = c.c_void_p, c.c_char_p, c.c_int
        create = bind(api, "TessBaseAPICreate", ptr)
        initialize = bind(api, "TessBaseAPIInit2", integer, ptr, string, string, integer)
        set_psm = bind(api, "TessBaseAPISetPageSegMode", None, ptr, integer)
        self._delete = bind(api, "TessBaseAPIDelete", None, ptr)
        self._clear = bind(api, "TessBaseAPIClear", None, ptr)
        self._clear_adaptive = bind(api, "TessBaseAPIClearAdaptiveClassifier", None, ptr)
        self._set_image = bind(api, "TessBaseAPISetImage2", None, ptr, ptr)
        self._get_text = bind(api, "TessBaseAPIGetUTF8Text", ptr, ptr)
        self._delete_text = bind(api, "TessDeleteText", None, ptr)
        self._read_png = bind(lept, "pixReadMem", ptr, string, c.c_size_t)
        self._destroy_pix = bind(lept, "pixDestroy", None, c.POINTER(ptr))
        self.handle = create()
        # Check native engine allocation.
        if not self.handle:
            raise RuntimeError("Tesseract engine allocation failed.")
        try:
            if initialize(self.handle, str(directory).encode("utf-8"), LANGUAGE.encode("ascii"), 1):
                raise RuntimeError("Could not initialize custom traineddata via Tesseract C API.")
            set_psm(self.handle, psm)
            self.predict(Image.new("L", (256, 64), 255))
            atexit.register(self.close)
        except BaseException:
            self.close()
            raise

    # Free the native engine handle.
    def close(self):
        atexit.unregister(self.close)
        if self.handle:
            self._delete(self.handle)
            self.handle = None

    # Encode and recognize one image through the C API.
    def predict(self, image):
        start = perf_counter()
        stream = io.BytesIO()
        image.save(stream, format="PNG")
        payload = stream.getvalue()
        pix = c.c_void_p(self._read_png(payload, len(payload)))
        # Reject images Leptonica cannot decode.
        if not pix:
            raise RuntimeError("Leptonica could not read the prepared image.")
        try:
            self._set_image(self.handle, pix)
            text = self._get_text(self.handle)
            # Ensure recognition returned text.
            if not text:
                raise RuntimeError("Tesseract did not return text.")
            try:
                result = c.string_at(text).decode("utf-8", errors="replace").rstrip("\r\n\f")
                return PredictionResult(result, perf_counter() - start)
            finally:
                self._delete_text(text)
        finally:
            self._clear(self.handle)
            self._clear_adaptive(self.handle)
            self._destroy_pix(c.byref(pix))

# Locate the configured Tesseract executable.
def executable():
    return shutil.which(TESSERACT_EXE or "tesseract")

# Report whether Tesseract and the custom package are available.
def availability():
    if executable() is None:
        return False, "Tesseract is missing from PATH. Set TESSERACT_EXE to its executable."
    return source_status("tesseract", DIRECTORY, FILES)


# Resolve traineddata and choose the native or CLI backend.
def load_model():
    binary = executable()
    if binary is None:
        raise RuntimeError("Install Tesseract 5 and set TESSERACT_EXE or add it to PATH.")
    directory = resolve_model("tesseract", DIRECTORY, FILES)
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    # Validate the expected LSTM/PSM 13 model package.
    if summary["settings"]["psm"] != 13 or not summary["model"].startswith("Tesseract 5 LSTM"):
        raise ValueError("The supplied Tesseract summary does not match the expected LSTM/PSM 13 package.")
    psm = summary["settings"]["psm"]
    # Prefer the persistent C API on Windows, falling back to the CLI.
    if os.name == "nt":
        try:
            return NativeEngine(binary, psm, directory)
        except (OSError, AttributeError, RuntimeError) as error:
            logger.warning("Persistent Tesseract API unavailable, using untimed CLI: %s", error)
    return binary, psm, directory

# Dispatch recognition to the native engine or CLI fallback.
def predict(image, loaded):
    if isinstance(loaded, NativeEngine):
        return loaded.predict(image)
    return predict_cli(image, loaded)


# Run Tesseract as a subprocess without separate timing.
def predict_cli(image, loaded):
    binary, psm, *directories = loaded
    directory = directories[0] if directories else DIRECTORY
    with TemporaryDirectory(prefix="ocr-line-") as folder:
        path = Path(folder) / "line.png"
        image.save(path)
        result = subprocess.run(
            [binary, str(path), "stdout", "--tessdata-dir", str(directory),
             "-l", LANGUAGE, "--oem", "1", "--psm", str(psm)],
            capture_output=True, encoding="utf-8", errors="replace", timeout=60,
        )
        # Raise on non-zero process exit.
        if result.returncode:
            raise RuntimeError(f"Tesseract failed ({result.returncode}): {result.stderr.strip()}")
        return PredictionResult(result.stdout.rstrip("\r\n\f"), None)
