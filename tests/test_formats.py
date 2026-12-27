"""Unit tests for tools/check_formats.py GGUF v3 header reader and verifier."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import re
import struct
import sys
from tempfile import TemporaryDirectory
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.check_formats import (  # noqa: E402
    GGUF_MAGIC,
    GGUF_TYPE_ARRAY,
    GGUF_TYPE_STRING,
    GGUF_TYPE_UINT32,
    GGUF_VERSION,
    compare_gguf_models,
    main,
    read_gguf_header,
)


def _pack_gguf_string(value: str) -> bytes:
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _build_gguf_v3(
    tensors: list[tuple[str, tuple[int, ...], int, int]],
    metadata: list[tuple[str, int, bytes]] | None = None,
    *,
    magic: bytes = GGUF_MAGIC,
    version: int = GGUF_VERSION,
) -> bytes:
    metadata = metadata or []
    buf = bytearray()
    buf.extend(magic)
    buf.extend(struct.pack("<IQQ", version, len(tensors), len(metadata)))

    for key, val_type, payload in metadata:
        buf.extend(_pack_gguf_string(key))
        buf.extend(struct.pack("<I", val_type))
        buf.extend(payload)

    for name, dims, ggml_type, offset in tensors:
        buf.extend(_pack_gguf_string(name))
        buf.extend(struct.pack("<I", len(dims)))
        for dim in dims:
            buf.extend(struct.pack("<Q", dim))
        buf.extend(struct.pack("<IQ", ggml_type, offset))

    return bytes(buf)


def _sample_metadata() -> list[tuple[str, int, bytes]]:
    arr_payload = (
        struct.pack("<IQ", GGUF_TYPE_UINT32, 2)
        + struct.pack("<II", 10, 20)
    )
    return [
        ("general.architecture", GGUF_TYPE_STRING, _pack_gguf_string("llama")),
        ("general.file_type", GGUF_TYPE_UINT32, struct.pack("<I", 2)),
        ("tokenizer.ggml.scores", GGUF_TYPE_ARRAY, arr_payload),
    ]


class TestFormats(unittest.TestCase):
    def setUp(self) -> None:
        tmpdir = TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        self.tmp_path = Path(tmpdir.name)

    def test_read_gguf_header_parses_metadata_and_tensors(self) -> None:
        model_path = self.tmp_path / "model.gguf"
        raw = _build_gguf_v3(
            tensors=[
                ("token_embd.weight", (576, 49152), 2, 0),
                ("output_norm.weight", (576,), 0, 1024),
            ],
            metadata=_sample_metadata(),
        )
        model_path.write_bytes(raw)

        header = read_gguf_header(model_path)
        self.assertEqual(header.version, 3)
        self.assertEqual(header.tensor_count, 2)
        self.assertEqual(header.metadata_kv_count, 3)
        self.assertEqual(header.metadata["general.architecture"], "llama")
        self.assertEqual(header.metadata["general.file_type"], 2)
        self.assertEqual(header.type_counts(), {"F32": 1, "Q4_0": 1})
        self.assertEqual(header.tensors[0].name, "token_embd.weight")
        self.assertEqual(header.tensors[0].dimensions, (576, 49152))
        self.assertEqual(header.tensors[0].type_name, "Q4_0")

    def test_compare_gguf_models_matches_even_with_extra_metadata(self) -> None:
        lhs = self.tmp_path / "q4.gguf"
        rhs = self.tmp_path / "q4cal.gguf"
        tensors = [
            ("token_embd.weight", (576, 49152), 2, 0),
            ("blk.0.attn_norm.weight", (576,), 0, 512),
        ]
        lhs.write_bytes(_build_gguf_v3(tensors, metadata=_sample_metadata()[:1]))
        rhs.write_bytes(_build_gguf_v3(tensors, metadata=_sample_metadata()))

        result = compare_gguf_models(lhs, rhs)
        self.assertIs(result.matches, True)
        self.assertEqual(result.mismatches, ())
        self.assertEqual(result.lhs.size_bytes, lhs.stat().st_size)
        self.assertEqual(result.rhs.size_bytes, rhs.stat().st_size)
        self.assertEqual(result.lhs.sha256, hashlib.sha256(lhs.read_bytes()).hexdigest())
        self.assertEqual(result.rhs.sha256, hashlib.sha256(rhs.read_bytes()).hexdigest())
        self.assertEqual(result.lhs.type_counts, {"F32": 1, "Q4_0": 1})

    def test_compare_gguf_models_detects_quant_type_mismatch(self) -> None:
        lhs = self.tmp_path / "q4.gguf"
        rhs = self.tmp_path / "q8.gguf"
        lhs.write_bytes(_build_gguf_v3([("blk.0.ffn_up.weight", (576, 1536), 2, 0)]))
        rhs.write_bytes(_build_gguf_v3([("blk.0.ffn_up.weight", (576, 1536), 8, 0)]))

        result = compare_gguf_models(lhs, rhs)
        self.assertIs(result.matches, False)
        self.assertTrue(
            any(
                "Quant type mismatch for blk.0.ffn_up.weight: Q4_0 vs Q8_0" in m
                for m in result.mismatches
            )
        )
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main([str(lhs), str(rhs)]), 1)

    def test_compare_gguf_models_detects_dimension_mismatch(self) -> None:
        lhs = self.tmp_path / "a.gguf"
        rhs = self.tmp_path / "b.gguf"
        lhs.write_bytes(_build_gguf_v3([("blk.0.ffn_up.weight", (576, 1536), 2, 0)]))
        rhs.write_bytes(_build_gguf_v3([("blk.0.ffn_up.weight", (576, 1537), 2, 0)]))

        result = compare_gguf_models(lhs, rhs)
        self.assertIs(result.matches, False)
        self.assertTrue(
            any("Dimension mismatch for blk.0.ffn_up.weight" in m for m in result.mismatches)
        )

    def test_compare_gguf_models_detects_name_and_count_mismatch(self) -> None:
        lhs = self.tmp_path / "a.gguf"
        rhs = self.tmp_path / "b.gguf"
        lhs.write_bytes(
            _build_gguf_v3(
                [
                    ("a.weight", (4, 4), 2, 0),
                    ("b.weight", (4, 4), 2, 64),
                ]
            )
        )
        rhs.write_bytes(_build_gguf_v3([("a.weight", (4, 4), 2, 0)]))

        result = compare_gguf_models(lhs, rhs)
        self.assertIs(result.matches, False)
        self.assertTrue(any("Tensor count mismatch: 2 vs 1" in m for m in result.mismatches))
        self.assertTrue(
            any("Missing tensor" in m and "b.weight" in m for m in result.mismatches)
        )

    def test_compare_gguf_models_detects_tensor_order_mismatch(self) -> None:
        lhs = self.tmp_path / "a.gguf"
        rhs = self.tmp_path / "b.gguf"
        lhs.write_bytes(
            _build_gguf_v3([("a.weight", (4, 4), 2, 0), ("b.weight", (4, 4), 2, 64)])
        )
        rhs.write_bytes(
            _build_gguf_v3([("b.weight", (4, 4), 2, 0), ("a.weight", (4, 4), 2, 64)])
        )

        result = compare_gguf_models(lhs, rhs)
        self.assertIs(result.matches, False)
        self.assertTrue(any("Tensor order differs" in m for m in result.mismatches))

    def test_read_gguf_header_rejects_invalid_files(self) -> None:
        cases = [
            (_build_gguf_v3([], magic=b"NOPE"), "Invalid GGUF magic"),
            (_build_gguf_v3([], version=2), "Unsupported GGUF version 2"),
            (b"GGUF\x03\x00", "Unexpected EOF"),
        ]
        for raw, err_fragment in cases:
            with self.subTest(err_fragment=err_fragment):
                bad = self.tmp_path / "bad.gguf"
                bad.write_bytes(raw)
                with self.assertRaisesRegex(ValueError, re.escape(err_fragment)):
                    read_gguf_header(bad)
                with redirect_stderr(io.StringIO()):
                    self.assertEqual(main([str(bad), str(bad)]), 2)

    def test_cli_json_output(self) -> None:
        lhs = self.tmp_path / "lhs.gguf"
        rhs = self.tmp_path / "rhs.gguf"
        payload = _build_gguf_v3([("w", (8,), 2, 0)])
        lhs.write_bytes(payload)
        rhs.write_bytes(payload)

        stdout = io.StringIO()
        with redirect_stdout(stdout):
            exit_code = main([str(lhs), str(rhs), "--json"])
        self.assertEqual(exit_code, 0)
        report = json.loads(stdout.getvalue())
        self.assertIs(report["matches"], True)
        self.assertEqual(report["lhs"]["tensor_count"], 1)
        self.assertEqual(report["lhs"]["type_counts"], {"Q4_0": 1})
        self.assertEqual(report["lhs"]["size_bytes"], len(payload))

    def test_local_q4_and_q4cal_match_if_present(self) -> None:
        q4 = REPO_ROOT / ".local/models/q4.gguf"
        q4cal = REPO_ROOT / ".local/models/q4cal.gguf"
        if not (q4.exists() and q4cal.exists()):
            self.skipTest("Local quantized models not prepared")

        result = compare_gguf_models(q4, q4cal)
        self.assertIs(result.matches, True)
        self.assertEqual(result.lhs.tensor_count, 272)
        self.assertEqual(result.lhs.type_counts, {"F32": 61, "Q4_0": 211})


if __name__ == "__main__":
    unittest.main()
