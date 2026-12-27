"""Privacy checks must distinguish report authors from readers."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools.summarize import scan_public_tree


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
