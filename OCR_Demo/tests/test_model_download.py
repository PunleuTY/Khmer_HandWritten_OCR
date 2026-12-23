# Standard library imports
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

# Local import
from utils.model_download import resolve_model, source_status


# Tests for model bundle resolution and caching.
class ModelDownloadTests(unittest.TestCase):
    # Check offline archive extraction and stable aliasing.
    def test_pinned_offline_archive_and_alias(self):
        names = ("encoder.onnx", "vocab.json")
        mapping = {"encoder.onnx": "package/encoder.onnx", "vocab.json": "package/vocab.json"}
        # Create a fake cached snapshot with an archive.
        with TemporaryDirectory() as directory:
            root = Path(directory)
            snapshot = root / "commit"
            snapshot.mkdir()
            # Write expected and unexpected archive entries.
            with ZipFile(snapshot / "bundle.zip", "w") as package:
                for name, member in mapping.items():
                    package.writestr(member, name)
                package.writestr("../../unexpected", "ignored")
            source = {"repo_id": "owner/model", "revision": "commit", "archive": "bundle.zip", "files": mapping}
            (root / "model_sources.json").write_text(json.dumps({"fixture": source}), encoding="utf-8")
            # Patch paths and offline environment for deterministic resolution.
            with patch("utils.model_download.ROOT", root), patch.dict(os.environ, {
                "OCR_MODEL_SOURCE": "hub", "HF_HUB_OFFLINE": "1",
            }), patch("utils.model_download.cache_root", return_value=root / "cache"), patch(
                "huggingface_hub.snapshot_download", return_value=str(snapshot)
            ) as download:
                self.assertTrue(source_status("fixture", root, names)[0])
                download.assert_not_called()
                resolved = resolve_model("fixture", root, names)
                self.assertEqual(resolve_model("fixture", root, names), resolved)
                self.assertEqual({p.name for p in resolved.iterdir()}, set(names))
                self.assertEqual((resolved / names[0]).read_text(), names[0])
                self.assertEqual(download.call_args.kwargs["revision"], "commit")
                self.assertEqual(download.call_args.kwargs["allow_patterns"], ["bundle.zip"])
                self.assertTrue(download.call_args.kwargs["local_files_only"])

    # Check pending configuration reports the exact missing keys.
    def test_pending_bundle_reports_exact_configuration_keys(self):
        from inference.netra_ft import FILE_SIZES, NETRA_FT_DIR

        with TemporaryDirectory() as directory, patch.dict(os.environ, {"OCR_MODEL_SOURCE": "hub"}):
            root = Path(directory)
            (root / "model_sources.json").write_text('{"netra_ft": {"repo_id": "TO_BE_FILLED"}}', encoding="utf-8")
            # Resolve status against the temporary configuration.
            with patch("utils.model_download.ROOT", root):
                available, reason = source_status("netra_ft", NETRA_FT_DIR, FILE_SIZES)
            self.assertFalse(available)
            self.assertIn("repo_id", reason)
            self.assertIn("files.netra-model.json", reason)
