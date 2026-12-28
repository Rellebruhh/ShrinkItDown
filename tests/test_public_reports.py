"""Privacy checks must distinguish report authors from readers."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools.report_privacy import scan_public_tree
from tools.screen_quantized import compare_saved_reference


class PublicReportTests(unittest.TestCase):
    @patch.dict("os.environ", USER="runner")
    def test_reader_username_can_match_archive_vocabulary(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = root / "notes.txt"
            artifact.write_text("archived runner script", encoding="utf-8")
            scan_public_tree(root)
            with self.assertRaisesRegex(ValueError, "current username"):
                scan_public_tree(root, source_user="runner")
            for private in ("/home/runner/data", "device_serial", "hostname"):
                artifact.write_text(private, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "private/device"):
                    scan_public_tree(root)

    def test_optional_reference_must_be_complete_and_verified_if_present(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "current.jsonl"
            raw.write_text('{"id":"sample","response":"ok"}\n', encoding="utf-8")
            manifest = {"model_sha256": "a" * 64, "raw_sha256": hashlib.sha256(raw.read_bytes()).hexdigest()}
            self.assertEqual(compare_saved_reference(root, raw, manifest), {"available": False})
            prior = root / "runs/screen-smollm2-135m-f16"
            prior.mkdir(parents=True)
            with self.assertRaises(FileNotFoundError):
                compare_saved_reference(root, raw, manifest)
            (prior / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            (prior / "raw.jsonl").write_bytes(raw.read_bytes())
            self.assertTrue(compare_saved_reference(root, raw, manifest)["all_exact_match"])
            (prior / "raw.jsonl").write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                compare_saved_reference(root, raw, manifest)
