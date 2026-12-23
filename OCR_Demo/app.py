import gc
import hashlib
import io
import logging
import sys
from time import perf_counter

import streamlit as st
from PIL import Image, UnidentifiedImageError

from config import MAX_PIXELS
from shared.metrics import calculate_text_metrics
from inference.registry import MODELS_BY_ID, RECOGNITION_LOCK

logger = logging.getLogger(__name__)

def read_image(data):
    with Image.open(io.BytesIO(data)) as image:
        if image.format not in {"JPEG", "PNG"}:
            raise ValueError("Upload an actual JPEG or PNG image.")
        if image.width * image.height > MAX_PIXELS:
            raise ValueError("The image exceeds the 20 megapixel upload limit.")
        image.load()
        return image.copy()

def check_availability():
    statuses = {}
    for identifier, entry in MODELS_BY_ID.items():
        try:
            statuses[identifier] = entry.availability()
        except Exception as error:
            logger.exception("Availability check failed for %s", identifier)
            statuses[identifier] = (False, str(error) or "Availability check failed.")
    return statuses


def elapsed_label(seconds):
    if seconds is None:
        return "N/A"
    if 0 < seconds < 0.01:
        return f"{seconds:.2g}"
    return f"{seconds:.2f}"


def display_result(position, entry, result, ground_truth):
    scores = None
    seconds = result.get("recognition_seconds")
    status = result["status"]
    note = result.get("error") or ""
    with st.container(border=True):
        st.subheader(f"{position}. {entry.name}")
        if status == "Succeeded":
            st.write("Extracted text")
            if result["text"]:
                st.code(result["text"], language=None, wrap_lines=True)
            else:
                st.info("No text was recognized.")
            if ground_truth != "":
                try:
                    cer, wer = calculate_text_metrics(ground_truth, result["text"])
                    scores = {"cer": 100 * cer, "wer": 100 * wer}
                except Exception as error:
                    logger.exception("KHCWER scoring failed for %s", entry.name)
                    note = "KHCWER scoring failed"
                    st.error(f"KHCWER could not score this text. {error}")
            if seconds is None:
                reason = getattr(entry.backend(), "TIMING_UNAVAILABLE_REASON",
                                 "This adapter cannot separate recognition from initialization.")
                st.caption(reason)
                note = " · ".join(filter(None, (note, reason)))
        elif status == "Failed":
            st.error(note)
            if "cuda" in note.lower() or "out of memory" in note.lower():
                st.info("For CRNN GPU errors, restart with OCR_DEVICE=cpu.")
        else:
            st.warning(f"Unavailable · {note}")
        if result.get("cleanup_error"):
            st.warning("Resource cleanup reported an error. See the terminal log.")
        cer, wer, elapsed = st.columns(3)
        cer.metric("CER", f"{scores['cer']:.2f}%" if scores else "N/A")
        wer.metric("WER", f"{scores['wer']:.2f}%" if scores else "N/A")
        elapsed.metric("Recognition Time", f"{elapsed_label(seconds)} s" if seconds is not None else "N/A")
    return {
        "Model": entry.name,
        "CER (%)": f"{scores['cer']:.2f}" if scores else "N/A",
        "WER (%)": f"{scores['wer']:.2f}" if scores else "N/A",
        "Recognition Time (s)": elapsed_label(seconds),
        "Status": f"{status} · {note}" if note else status,
    }


def completion(results):
    statuses = [result["status"] for result in results.values()]
    return (f"Recognition completed: {statuses.count('Succeeded')} successful, "
            f"{statuses.count('Failed')} failed, {statuses.count('Unavailable')} unavailable.")


def run_models(image, data, statuses, results, ground_truth, progress):
    total = sum(available for available, _ in statuses.values())
    processed = 0
    for position, (identifier, entry) in enumerate(MODELS_BY_ID.items(), 1):
        available, message = statuses[identifier]
        if not available:
            results[identifier] = {"status": "Unavailable", "error": message}
            display_result(position, entry, results[identifier], ground_truth)
            continue

        progress.progress(processed / total, text=f"{processed}/{total} processed · Waiting to load {entry.name}")
        with RECOGNITION_LOCK:
            model = None
            start = perf_counter()
            try:
                try:
                    progress.progress(processed / total, text=f"{processed}/{total} processed · Loading {entry.name}")
                    model = entry.load()
                    logger.info("%s initialization %.3f s", identifier, perf_counter() - start)
                    progress.progress(processed / total, text=f"{processed}/{total} processed · Running {entry.name}")
                    prediction = entry.predict_upload(image, data, model)
                    logger.info("%s recognition %s s, total request %.3f s", identifier,
                                prediction.recognition_seconds, perf_counter() - start)
                    result = {"status": "Succeeded", "text": prediction.text,
                              "recognition_seconds": prediction.recognition_seconds}
                except Exception as error:
                    logger.exception("Recognition failed for %s", identifier)
                    result = {"status": "Failed", "error": str(error) or type(error).__name__}
                results[identifier] = result
                display_result(position, entry, result, ground_truth)
                processed += 1
                progress.progress(processed / total,
                                  text=f"{processed}/{total} processed · {entry.name} · {result['status']}")
            finally:
                try:
                    close = getattr(model, "close", None)
                    if close:
                        close()
                except Exception:
                    logger.exception("Resource cleanup failed for %s", identifier)
                    if identifier in results:
                        results[identifier]["cleanup_error"] = True
                finally:
                    close = model = None
                    gc.collect()
                    torch = sys.modules.get("torch")
                    if torch is not None and torch.cuda.is_initialized():
                        try:
                            torch.cuda.empty_cache()
                        except Exception:
                            logger.exception("CUDA cache cleanup failed for %s", identifier)
    progress.progress(1.0, text=completion(results))

def render():
    st.set_page_config(page_title="Khmer Handwritten OCR", layout="centered")
    st.title("Khmer Handwritten OCR")
    st.caption("Computer Vision — Final Project")
    st.write("Upload a cropped image containing one handwritten text line.")

    st.subheader("Image upload")
    uploaded = st.file_uploader("Handwritten text line", type=["jpg", "jpeg", "png"], key="image")
    image = None
    image_key = None
    if uploaded:
        data = uploaded.getvalue()
        try:
            image = read_image(data)
            image_key = hashlib.sha256(data).hexdigest()
            st.image(image, caption=f"{uploaded.name} · {image.width} × {image.height} px")
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as error:
            logger.warning("Image upload failed: %s", error)
            st.error("The image could not be opened. Check that it is a valid JPEG or PNG within the size limit.")

    run = st.session_state.get("recognition")
    if run and (run["key"] != image_key or image is None):
        st.session_state.pop("recognition", None)
        run = None

    st.subheader("Ground truth")
    ground_truth = st.text_area("Correct transcription (optional)", key="ground_truth",
                                help="Khmer, English, or mixed text. Editing this updates the scores only.")

    statuses = check_availability()
    any_available = any(available for available, _ in statuses.values())
    button = st.empty()
    start_run = button.button("Recognize All Models", type="primary",
                              disabled=not any_available or image is None)
    if not any_available:
        st.warning("No OCR models are available.")
        if run is None:
            for identifier, entry in MODELS_BY_ID.items():
                st.caption(f"{entry.name} · {statuses[identifier][1]}")

    if start_run:
        button.button("Recognize All Models", type="primary", key="recognition_running", disabled=True)
        results = {}
        run = {"key": image_key, "results": results, "complete": False}
        st.session_state["recognition"] = run
        progress = st.empty()
        st.subheader("Recognition results")
        run_models(image, data, statuses, results, ground_truth, progress)
        run["complete"] = True
        st.rerun()
    elif run:
        results = run["results"]
        if run["complete"]:
            st.progress(1.0, text=completion(results))
        else:
            st.warning("The previous run was interrupted. Start a fresh run to compare all models.")
        st.subheader("Recognition results")
        rows = [display_result(position, entry, results[identifier], ground_truth)
                for position, (identifier, entry) in enumerate(MODELS_BY_ID.items(), 1)
                if identifier in results]
    else:
        return

    st.caption("Recognition time includes image preprocessing, model inference and decoding. "
               "Model loading, initialization and CER/WER calculation are excluded.")
    if rows:
        st.subheader("Comparative Results")
        st.caption("Scores and recognition times for the current uploaded image.")
        st.dataframe(rows, hide_index=True, width="stretch")

if __name__ == "__main__":
    render()
