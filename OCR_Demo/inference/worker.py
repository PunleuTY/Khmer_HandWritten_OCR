"""Persistent local worker transport. Only tagged JSON lines carry results."""
import atexit
import base64
import json
import logging
from queue import Empty, Queue
import subprocess
import sys
from threading import Lock, Thread
from time import perf_counter
import traceback

from config import ROOT

TAG = "OCR_JSON="
logger = logging.getLogger(__name__)


def _read_output(stream, messages):
    try:
        for line in stream:
            if line.startswith(TAG):
                messages.put(json.loads(line[len(TAG):]))
            else:
                logger.debug("%s", line.rstrip())
    finally:
        messages.put({"error": "OCR worker exited. See the terminal for details."})


class Worker:
    def __init__(self, python, module, env=None):
        start = perf_counter()
        self._lock = Lock()
        self.messages = Queue()
        self.process = subprocess.Popen(
            [str(python), "-X", "utf8", "-B", "-m", module], cwd=ROOT,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, encoding="utf-8", bufsize=1, env=env,
        )
        Thread(target=_read_output, args=(self.process.stdout, self.messages), daemon=True).start()
        atexit.register(self.close)
        try:
            if self._receive().get("ready") is not True:
                raise RuntimeError("OCR worker did not signal readiness.")
        except BaseException:
            self.close()
            raise
        logger.info("%s initialized in %.3f s", module, perf_counter() - start)

    def _receive(self):
        try:
            result = self.messages.get(timeout=300)
        except Empty as error:
            raise RuntimeError("OCR worker timed out. Check model files and network access.") from error
        if "error" in result:
            raise RuntimeError(result["error"])
        return result

    def request(self, payload):
        with self._lock:
            try:
                self.process.stdin.write(json.dumps({"image": base64.b64encode(payload).decode("ascii")}) + "\n")
                self.process.stdin.flush()
                return self._receive()
            except (OSError, RuntimeError, ValueError):
                self._close()
                raise

    @property
    def alive(self):
        return self.process.poll() is None

    def close(self):
        with self._lock:
            self._close()

    def _close(self):
        atexit.unregister(self.close)
        if not self.process.stdin.closed:
            self.process.stdin.close()
        try:
            self.process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.process.stdout.close()


def serve(initialize):
    logging.basicConfig(level=logging.INFO)

    def send(data):
        print(TAG + json.dumps(data, ensure_ascii=True, allow_nan=False), flush=True)

    try:
        recognize = initialize()
        send({"ready": True})
        for line in sys.stdin:
            payload = base64.b64decode(json.loads(line)["image"], validate=True)
            send(recognize(payload))
    except Exception as error:
        traceback.print_exc()
        send({"error": f"{type(error).__name__}: {error}"})
