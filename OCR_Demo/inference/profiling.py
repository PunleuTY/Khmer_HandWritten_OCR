"""Optional runtime measurements outside the recognition timers."""

from contextlib import contextmanager
import logging
import os
import shutil
import subprocess
from time import perf_counter

logger = logging.getLogger(__name__)


@contextmanager
def phase(label):
    start = perf_counter()
    try:
        yield
    finally:
        logger.info("%s %.3f s", label, perf_counter() - start)


def memory_snapshot(resident):
    if os.getenv("OCR_PROFILE_MEMORY") != "1":
        return
    try:
        import psutil

        parent = psutil.Process()
        processes = [parent, *parent.children(recursive=True)]
        rss = sum(p.memory_info().rss for p in processes if p.is_running())
        logger.info("Resident models=%s; app/worker RSS %.0f MiB; system available %.0f MiB",
                    ", ".join(resident), rss / 2**20, psutil.virtual_memory().available / 2**20)
    except Exception as error:
        logger.debug("RAM sampling unavailable: %s", error)
    binary = shutil.which("nvidia-smi")
    if binary:
        try:
            used = subprocess.check_output(
                [binary, "--query-gpu=memory.used,memory.total", "--format=csv,noheader"],
                text=True, timeout=3, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            ).strip()
            logger.info("System GPU used/total: %s", used)
        except (OSError, subprocess.SubprocessError) as error:
            logger.debug("GPU sampling unavailable: %s", error)
