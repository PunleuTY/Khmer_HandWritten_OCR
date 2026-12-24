"""Process-wide, lazy model ownership for both Streamlit workflows."""

import atexit
import logging
from time import perf_counter

from .registry import MODELS_BY_ID, RECOGNITION_LOCK
from .profiling import memory_snapshot

logger = logging.getLogger(__name__)


class ModelManager:
    def __init__(self):
        self._models = {}

    def recognize(self, identifier, image, data):
        entry = MODELS_BY_ID[identifier]
        request_start = perf_counter()
        with RECOGNITION_LOCK:
            model = self._models.get(identifier)
            if model is not None and not getattr(model, "alive", True):
                self._models.pop(identifier)
                self._close(identifier, model)
                model = None
            reused = model is not None
            try:
                if not reused:
                    start = perf_counter()
                    model = entry.load()
                    self._models[identifier] = model
                    logger.info("%s cold initialization %.3f s (includes load and warm-up)",
                                identifier, perf_counter() - start)
                prediction = entry.predict_upload(image, data, model)
                logger.info("%s %s recognition=%s s total_request=%.3f s",
                            identifier, "warm/reused" if reused else "cold",
                            prediction.recognition_seconds, perf_counter() - request_start)
                memory_snapshot(self._models)
                return prediction
            except Exception:
                if model is not None and not getattr(model, "alive", True):
                    self._models.pop(identifier, None)
                    self._close(identifier, model)
                logger.info("%s %s failed after %.3f s", identifier,
                            "warm" if reused else "cold", perf_counter() - request_start)
                raise

    @staticmethod
    def _close(identifier, model):
        try:
            close = getattr(model, "close", None)
            if close:
                close()
        except Exception:
            logger.exception("Resource cleanup failed for %s", identifier)

    def close(self):
        with RECOGNITION_LOCK:
            while self._models:
                identifier, model = self._models.popitem()
                self._close(identifier, model)


manager = ModelManager()
atexit.register(manager.close)
