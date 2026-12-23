# Standard library imports
import io
import unittest
from unittest.mock import Mock, patch
from weakref import ref

# Third-party imports
from PIL import Image
from streamlit.testing.v1 import AppTest

# Local imports
from config import ROOT
from inference.registry import MODELS_BY_ID, OCRModel
from inference.result import PredictionResult
from test_inference import DATASET, predictions


# Build an in-memory test upload.
def upload(name, color, fmt):
    buffer = io.BytesIO()
    Image.new("RGB", (80, 30), color).save(buffer, format=fmt)
    return name, buffer.getvalue(), f"image/{fmt.lower()}"


# Tests for the Streamlit application workflow.
class AppWorkflow(unittest.TestCase):
    # Launch the app and wait for its first render.
    def app(self):
        return AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run()

    # Check sequential model execution, scoring and state handling.
    def test_sequential_results_and_state(self):
        events = []
        active = []
        entries = {}
        # Install mock models that record lifecycle events.
        for identifier in MODELS_BY_ID:
            entry = Mock()
            entry.name = identifier
            entry.availability.return_value = (True, "Available")
            entries[identifier] = entry

            # Mock model initialization with closure tracking.
            def load(key=identifier):
                self.assertFalse(active)
                active.append(key)
                events.append(("load", key))
                model = Mock()

                # Mock model cleanup with closure tracking.
                def close():
                    events.append(("close", active.pop()))

                model.close.side_effect = close
                return model

            # Mock inference with one deliberate failure.
            def predict(image, data, model, key=identifier):
                self.assertEqual(image.size, (80, 30))
                self.assertEqual(active, [key])
                events.append(("predict", key))
                if key == "crnn":
                    raise RuntimeError("Test model failure")
                return PredictionResult("" if key == "tesseract" else "Khmer", 0.001)

            entry.load.side_effect = load
            entry.predict_upload.side_effect = predict

        # Run the app with mocked model registry.
        with patch.dict(MODELS_BY_ID, entries, clear=True):
            app = self.app()
            self.assertFalse(app.selectbox)
            self.assertTrue(app.button[0].disabled)
            app.file_uploader[0].set_value(upload("line.png", "white", "PNG")).run()
            app.button[0].click().run()
            self.assertFalse(app.exception)
            expected = [(event, key) for key in entries
                        for event in ("load", "predict", "close")]
            self.assertEqual(events, expected)
            self.assertFalse(active)
            self.assertIn("5 successful, 1 failed, 0 unavailable", app.get("progress")[0].proto.text)
            self.assertTrue(any("No text was recognized." in item.value for item in app.info))
            self.assertEqual(app.metric[0].value, "N/A")
            self.assertEqual(app.metric[2].value, "0.001 s")
            self.assertEqual(app.dataframe[0].value["Model"].tolist(), list(entries))
            self.assertEqual(app.subheader[-1].value, "Comparative Results")
            first = app.session_state["recognition"]

            # Update ground truth and check scoring changes.
            with patch("shared.metrics.calculate_text_metrics", side_effect=[
                RuntimeError("Test scoring failure"), (1.0, 1.0),
                (0.0, 0.0), (0.8, 0.9), (0.0, 0.0),
            ]):
                app.text_area(key="ground_truth").set_value("Khmer").run()
            self.assertEqual(events, expected)
            self.assertEqual(app.session_state["recognition"], first)
            self.assertEqual(app.metric[0].value, "N/A")
            self.assertEqual(app.metric[6].value, "100.00%")
            self.assertEqual(app.metric[9].value, "0.00%")
            self.assertEqual(app.metric[12].value, "80.00%")
            self.assertEqual(app.metric[15].value, "0.00%")

            # Rerun and replace the uploaded image.
            app.button[0].click().run()
            self.assertEqual(events, expected * 2)
            app.file_uploader[0].set_value(upload("line.jpg", "black", "JPEG")).run()
            self.assertFalse(app.metric)
            app.button[0].click().run()
            self.assertEqual(events, expected * 3)
            # Check clearing and invalid uploads.
            app.file_uploader[0].set_value(None).run()
            self.assertFalse(app.metric)
            app.file_uploader[0].set_value(("broken.png", b"broken", "image/png")).run()
            self.assertTrue(app.error)
            self.assertTrue(app.button[0].disabled)
            # Check the no-models-available state.
            for entry in entries.values():
                entry.availability.return_value = False, "Unavailable test model"
            app.file_uploader[0].set_value(upload("line.png", "white", "PNG")).run()
            self.assertTrue(app.button[0].disabled)
            self.assertIn("No OCR models are available.", app.warning[0].value)

    # Compare real model outputs with direct inference and check worker cleanup.
    def test_real_models_and_worker_release(self):
        row = predictions("original")[0]
        path = DATASET / row["image"]
        direct = {}
        workers = []
        released = []
        original_load = OCRModel.load

        # Track subsequent loads and worker/model references.
        def track_load(entry):
            self.assertTrue(all(reference() is None for reference in released))
            self.assertTrue(all(worker.poll() is not None for worker in workers))
            model = original_load(entry)
            if hasattr(model, "alive"):
                workers.append(getattr(model, "worker", model).process)
            if entry.adapter == "crnn":
                released.append(ref(model[0]))
            elif entry.adapter == "pp_ocrv5":
                released.extend(ref(model.decoder[index]) for index in (2, 3))
                released.extend(ref(neural) for neural in model.decoder[6])
            elif hasattr(model, "close"):
                released.append(ref(model))
            return model

        data = path.read_bytes()
        vl_available = MODELS_BY_ID["model_5"].availability()[0]
        ft_available = MODELS_BY_ID["netra_ft"].availability()[0]
        # Collect direct predictions for comparison.
        with Image.open(path) as image:
            for identifier, entry in MODELS_BY_ID.items():
                if identifier == "model_5" or not entry.availability()[0]:
                    continue
                model = entry.load()
                try:
                    direct[identifier] = entry.predict_upload(image, data, model).text
                finally:
                    close = getattr(model, "close", None)
                    if close:
                        close()
                    del close, model
        expected_direct = ["baseline", "crnn", "tesseract", "pp_ocrv5"]
        if ft_available:
            expected_direct.append("netra_ft")
        self.assertEqual(list(direct), expected_direct)

        # Run the app twice and verify workers exit between loads.
        app = self.app()
        mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        app.file_uploader[0].set_value((path.name, data, mime)).run()
        app.text_area(key="ground_truth").set_value(row["ground_truth"]).run()
        with patch.object(OCRModel, "load", track_load):
            for attempt in range(2):
                app.button[0].click().run()
                self.assertFalse(app.exception)
                self.assertFalse(app.error)
                self.assertEqual(len(workers), (attempt + 1) * (2 + vl_available + ft_available))
                self.assertTrue(all(worker.poll() is not None for worker in workers))
                self.assertTrue(all(reference() is None for reference in released))
                results = app.session_state["recognition"]["results"]
                # Verify successful results match direct predictions.
                self.assertEqual({key: value["text"] for key, value in results.items()
                                  if value["status"] == "Succeeded" and key != "model_5"}, direct)
                vl = results["model_5"]
                # Check PaddleOCR-VL result state.
                if vl_available:
                    self.assertEqual(vl["status"], "Succeeded")
                    self.assertGreater(vl["recognition_seconds"], 0)
                    self.assertTrue(any("\u1780" <= char <= "\u17ff" for char in vl["text"]))
                    table = app.dataframe[0].value
                    self.assertEqual(table.iloc[4]["Model"], "PaddleOCR-VL (LoRA Fine-tuned)")
                    self.assertNotEqual(table.iloc[4]["CER (%)"], "N/A")
                else:
                    self.assertEqual(vl["status"], "Unavailable")
                table = app.dataframe[0].value
                self.assertEqual(table.iloc[5]["Model"], "Netra-OCR (Fine-tuned)")
                self.assertEqual(results["netra_ft"]["status"], "Succeeded" if ft_available else "Unavailable")
                # Check Netra fine-tuned result state.
                if ft_available:
                    self.assertGreater(results["netra_ft"]["recognition_seconds"], 0)
                    self.assertNotEqual(table.iloc[5]["CER (%)"], "N/A")
                self.assertTrue(all(any("\u1780" <= char <= "\u17ff" for char in text)
                                    for text in direct.values()))
                print(path.name, app.dataframe[0].value.to_string(index=False))
