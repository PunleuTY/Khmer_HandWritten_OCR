# Standard library imports
import gc
import hashlib
import io
import logging
import sys
from time import perf_counter

# Third-party imports
import streamlit as st
from PIL import Image, UnidentifiedImageError

# Local imports
from config import MAX_PIXELS
from shared.metrics import calculate_text_metrics
from inference.registry import MODELS_BY_ID, RECOGNITION_LOCK

# Module logger
logger = logging.getLogger(__name__)

# Validate and load an uploaded image.
def read_image(data):
    with Image.open(io.BytesIO(data)) as image:
        # Restrict uploads to JPEG and PNG.
        if image.format not in {"JPEG", "PNG"}:
            raise ValueError("Upload an actual JPEG or PNG image.")
        # Enforce the pixel limit.
        if image.width * image.height > MAX_PIXELS:
            raise ValueError("The image exceeds the 20 megapixel upload limit.")
        image.load()
        return image.copy()

# Check availability for every registered model.
def check_availability():
    statuses = {}
    # Query each model entry and capture failures.
    for identifier, entry in MODELS_BY_ID.items():
        try:
            statuses[identifier] = entry.availability()
        except Exception as error:
            logger.exception("Availability check failed for %s", identifier)
            statuses[identifier] = (False, str(error) or "Availability check failed.")
    return statuses


# Format an elapsed-time label for display.
def elapsed_label(seconds):
    # Handle missing timing data.
    if seconds is None:
        return "N/A"
    # Show extra precision for very short durations.
    if 0 < seconds < 0.01:
        return f"{seconds:.2g}"
    return f"{seconds:.2f}"


# Render one model result and return its summary row.
def display_result(position, entry, result, ground_truth):
    scores = None
    seconds = result.get("recognition_seconds")
    status = result["status"]
    note = result.get("error") or ""
    # Render a bordered result card.
    with st.container(border=True):
        st.subheader(f"{position}. {entry.name}")
        # Show recognized text and score errors.
        if status == "Succeeded":
            st.write("Extracted text")
            if result["text"]:
                st.code(result["text"], language=None, wrap_lines=True)
            else:
                st.info("No text was recognized.")
            # Score against ground truth when provided.
            if ground_truth != "":
                try:
                    cer, wer = calculate_text_metrics(ground_truth, result["text"])
                    scores = {"cer": 100 * cer, "wer": 100 * wer}
                except Exception as error:
                    logger.exception("KHCWER scoring failed for %s", entry.name)
                    note = "KHCWER scoring failed"
                    st.error(f"KHCWER could not score this text. {error}")
            # Explain when timing is unavailable.
            if seconds is None:
                reason = getattr(entry.backend(), "TIMING_UNAVAILABLE_REASON",
                                 "This adapter cannot separate recognition from initialization.")
                st.caption(reason)
                note = " · ".join(filter(None, (note, reason)))
        # Surface failed or unavailable model states.
        elif status == "Failed":
            st.error(note)
            if "cuda" in note.lower() or "out of memory" in note.lower():
                st.info("For CRNN GPU errors, restart with OCR_DEVICE=cpu.")
        else:
            st.warning(f"Unavailable · {note}")
        # Show cleanup warnings and metric values.
        if result.get("cleanup_error"):
            st.warning("Resource cleanup reported an error. See the terminal log.")
        cer, wer, elapsed = st.columns(3)
        cer.metric("CER", f"{scores['cer']:.2f}%" if scores else "N/A")
        wer.metric("WER", f"{scores['wer']:.2f}%" if scores else "N/A")
        elapsed.metric("Recognition Time", f"{elapsed_label(seconds)} s" if seconds is not None else "N/A")
    # Return a row for the comparison table.
    return {
        "Model": entry.name,
        "CER (%)": f"{scores['cer']:.2f}" if scores else "N/A",
        "WER (%)": f"{scores['wer']:.2f}" if scores else "N/A",
        "Recognition Time (s)": elapsed_label(seconds),
        "Status": f"{status} · {note}" if note else status,
    }


# Build the progress completion summary.
def completion(results):
    statuses = [result["status"] for result in results.values()]
    return (f"Recognition completed: {statuses.count('Succeeded')} successful, "
            f"{statuses.count('Failed')} failed, {statuses.count('Unavailable')} unavailable.")


# Run every available model sequentially and show progress.
def run_models(image, data, statuses, results, ground_truth, progress):
    total = sum(available for available, _ in statuses.values())
    processed = 0
    # Process each model in registry order.
    for position, (identifier, entry) in enumerate(MODELS_BY_ID.items(), 1):
        available, message = statuses[identifier]
        # Record models that cannot run.
        if not available:
            results[identifier] = {"status": "Unavailable", "error": message}
            display_result(position, entry, results[identifier], ground_truth)
            continue

        # Serialize model load and inference, then release resources.
        progress.progress(processed / total, text=f"{processed}/{total} processed · Waiting to load {entry.name}")
        with RECOGNITION_LOCK:
            model = None
            start = perf_counter()
            # Load and run the model while capturing errors.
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
            # Close the model and clear GPU memory references.
            finally:
                try:
                    close = getattr(model, "close", None)
                    if close:
                        close()
                except Exception:
                    logger.exception("Resource cleanup failed for %s", identifier)
                    if identifier in results:
                        results[identifier]["cleanup_error"] = True
                # Drop references and collect memory after cleanup.
                finally:
                    close = model = None
                    gc.collect()
                    torch = sys.modules.get("torch")
                    if torch is not None and torch.cuda.is_initialized():
                        try:
                            torch.cuda.empty_cache()
                        except Exception:
                            logger.exception("CUDA cache cleanup failed for %s", identifier)
    # Show final progress summary.
    progress.progress(1.0, text=completion(results))

# Render the Streamlit page.
def render():
    # Page header and upload prompt.
    st.set_page_config(page_title="Khmer Handwritten OCR", layout="centered")
    st.title("Khmer Handwritten OCR")
    st.caption("Computer Vision — Final Project")
    st.write("Upload a cropped image containing one handwritten text line.")

    # Upload and validate the input image.
    st.subheader("Image upload")
    uploaded = st.file_uploader("Handwritten text line", type=["jpg", "jpeg", "png"], key="image")
    image = None
    image_key = None
    # Read valid uploads and remember their content hash.
    if uploaded:
        data = uploaded.getvalue()
        try:
            image = read_image(data)
            image_key = hashlib.sha256(data).hexdigest()
            st.image(image, caption=f"{uploaded.name} · {image.width} × {image.height} px")
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as error:
            logger.warning("Image upload failed: %s", error)
            st.error("The image could not be opened. Check that it is a valid JPEG or PNG within the size limit.")

    # Clear stale results when the image changes.
    run = st.session_state.get("recognition")
    if run and (run["key"] != image_key or image is None):
        st.session_state.pop("recognition", None)
        run = None

    # Optional ground-truth transcription for scoring.
    st.subheader("Ground truth")
    ground_truth = st.text_area("Correct transcription (optional)", key="ground_truth",
                                help="Khmer, English, or mixed text. Editing this updates the scores only.")

    # Check model availability and show the run button.
    statuses = check_availability()
    any_available = any(available for available, _ in statuses.values())
    button = st.empty()
    start_run = button.button("Recognize All Models", type="primary",
                              disabled=not any_available or image is None)
    # Explain when no models can run.
    if not any_available:
        st.warning("No OCR models are available.")
        if run is None:
            for identifier, entry in MODELS_BY_ID.items():
                st.caption(f"{entry.name} · {statuses[identifier][1]}")

    # Start a fresh recognition run.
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
    # Restore results from the previous session.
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

    # Timing caveat and comparison table footer.
    st.caption("Recognition time includes image preprocessing, model inference and decoding. "
               "Model loading, initialization and CER/WER calculation are excluded.")
    # Render the comparative results table when rows exist.
    if rows:
        st.subheader("Comparative Results")
        st.caption("Scores and recognition times for the current uploaded image.")
        st.dataframe(rows, hide_index=True, width="stretch")

# Run the Streamlit app directly.
if __name__ == "__main__":
    render()
