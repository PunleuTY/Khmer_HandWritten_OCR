from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class PredictionResult:
    text: str
    recognition_seconds: float | None

    def __post_init__(self):
        if not isinstance(self.text, str):
            raise TypeError("OCR text must be a string.")
        seconds = self.recognition_seconds
        if seconds is not None and (type(seconds) not in (float, int) or not isfinite(seconds) or seconds < 0):
            raise ValueError("Recognition duration must be finite and non-negative.")
