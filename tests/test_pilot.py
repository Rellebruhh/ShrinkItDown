"""Offline tests of the streaming runner and its experiment manifest."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import pilot


class PilotTests(unittest.TestCase):
    def test_partial_stream_cannot_count_as_success(self):
        with patch.object(pilot.http.client, "HTTPConnection") as connection:
            reply = connection.return_value.getresponse.return_value
            reply.status = 200
            reply.__iter__.return_value = [b'data: {"content":"{}","tokens_predicted":1}\n']
            record = pilot.complete(1, {"id": "x", "prompt": "example"}, 5)
        self.assertEqual(record["status"], "error")
        self.assertIn("without a stop", record["reason"])

    def test_split_and_digest_are_recorded_and_run_id_is_unique(self):
        with TemporaryDirectory() as directory:
            cases = Path(directory) / "cases.jsonl"
            cases.write_text('{"id":"x","prompt":"example"}\n')
            args = SimpleNamespace(cases=cases, out=Path(directory) / "run", server=cases,
                                   model=cases, threads=1, repeats=1, timeout=5,
                                   revision="unit-test", sample="test")
            with patch.object(pilot.subprocess, "Popen") as worker, \
                    patch.object(pilot, "wait_ready"), patch.object(pilot, "memory", return_value={}), \
                    patch.object(pilot, "complete", side_effect=[
                        {"status": "ok"}, {"id": "x", "status": "timeout", "latency_ms": 5000}
                    ]):
                worker.return_value.poll.return_value = None
                pilot.run(args)
                with self.assertRaises(FileExistsError):
                    pilot.run(args)
            manifest = json.loads((args.out / "manifest.json").read_text())
            self.assertEqual(manifest["sample"], "test")
            self.assertEqual(manifest["raw_sha256"], pilot.digest(args.out / "raw.jsonl"))
            self.assertEqual(json.loads((args.out / "raw.jsonl").read_text())["status"], "timeout")
