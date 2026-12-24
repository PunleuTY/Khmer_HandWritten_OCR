import io
import unittest
from unittest.mock import Mock, patch

from PIL import Image
from streamlit.testing.v1 import AppTest

from config import ROOT
from inference.model_manager import ModelManager
from inference.registry import MODELS_BY_ID
from inference.result import PredictionResult


def upload(name, color, fmt="PNG"):
    buffer = io.BytesIO()
    Image.new("RGB", (80, 30), color).save(buffer, format=fmt)
    return name, buffer.getvalue(), f"image/{fmt.lower()}"


class AppWorkflow(unittest.TestCase):
    def test_single_and_comparison_share_persistent_models(self):
        entries = {}
        calls = []
        for identifier in MODELS_BY_ID:
            entry = Mock()
            entry.name = identifier
            entry.availability.return_value = True, "Available"
            model = Mock(alive=True)
            entry.load.return_value = model

            def predict(image, data, loaded, key=identifier, item=model):
                self.assertIs(loaded, item)
                calls.append(key)
                return PredictionResult(key, 0.025)

            entry.predict_upload.side_effect = predict
            entries[identifier] = entry

        manager = ModelManager()
        with patch.dict(MODELS_BY_ID, entries, clear=True), patch("inference.model_manager.manager", manager):
            app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
            app.file_uploader(key="image").set_value(upload("all.png", "white")).run()
            app.file_uploader(key="single_image").set_value(upload("single.png", "gray")).run()
            app.selectbox(key="single_model").select("crnn").run()
            self.assertEqual(calls, [])
            app.button(key="single_run").click().run()
            self.assertEqual(calls, ["crnn"])
            first = app.session_state["single_recognition"]
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertEqual(calls, ["crnn", *entries])
            self.assertEqual(app.session_state["single_recognition"], first)
            self.assertEqual(len(app.dataframe[0].value), 6)

            app.file_uploader(key="image").set_value(upload("all2.jpg", "black", "JPEG")).run()
            app.button[0].click().run()
            self.assertEqual(calls, ["crnn", *entries, *entries])
            all_result = app.session_state["recognition"]
            app.selectbox(key="single_model").select("netra_ft").run()
            self.assertTrue("single_recognition" not in app.session_state)
            self.assertEqual(calls, ["crnn", *entries, *entries])
            app.button(key="single_run").click().run()
            app.file_uploader(key="single_image").set_value(upload("single2.png", "blue")).run()
            self.assertTrue("single_recognition" not in app.session_state)
            app.button(key="single_run").click().run()
            self.assertEqual(calls, ["crnn", *entries, *entries, "netra_ft", "netra_ft"])
            app.text_area(key="single_ground_truth").set_value("netra_ft").run()
            app.text_area(key="ground_truth").set_value("crnn").run()
            self.assertEqual(calls, ["crnn", *entries, *entries, "netra_ft", "netra_ft"])
            self.assertEqual(app.session_state["recognition"], all_result)
            self.assertFalse(app.exception)
            for entry in entries.values():
                entry.load.assert_called_once()
                entry.load.return_value.close.assert_not_called()

        manager.close()
        for entry in entries.values():
            entry.load.return_value.close.assert_called_once()

    def test_dead_worker_is_replaced_and_other_models_survive(self):
        failed, other = Mock(), Mock()
        first, replacement, second = (Mock(alive=True) for _ in range(3))
        failed.load.side_effect = [first, replacement]
        other.load.return_value = second

        def crash(*args):
            first.alive = False
            raise RuntimeError("Worker exited")

        other.predict_upload.return_value = PredictionResult("ok", 0.01)
        manager = ModelManager()
        with patch.dict(MODELS_BY_ID, {"a": failed, "b": other}, clear=True):
            def predict(*args):
                if args[-1] is first:
                    return crash(*args)
                return PredictionResult("retry", 0.01)
            failed.predict_upload.side_effect = predict
            with self.assertRaisesRegex(RuntimeError, "Worker exited"):
                manager.recognize("a", None, b"")
            self.assertEqual(manager.recognize("b", None, b"").text, "ok")
            self.assertEqual(manager.recognize("a", None, b"").text, "retry")
            first.close.assert_called_once()
            other.load.assert_called_once()
        manager.close()
