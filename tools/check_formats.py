#!/usr/bin/env python3
"""Stdlib-only GGUF v3 header reader and format verifier.

Verifies that two GGUF v3 model files share identical tensor names,
dimensions, and exact GGML quantization types, and reports tensor counts,
byte sizes, and SHA-256 hashes.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import struct
import sys
from typing import Any, BinaryIO

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3

# GGUF metadata value types (GGUF v3 spec)
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

_SCALAR_STRUCTS: dict[int, struct.Struct] = {
    GGUF_TYPE_UINT8: struct.Struct("<B"),
    GGUF_TYPE_INT8: struct.Struct("<b"),
    GGUF_TYPE_UINT16: struct.Struct("<H"),
    GGUF_TYPE_INT16: struct.Struct("<h"),
    GGUF_TYPE_UINT32: struct.Struct("<I"),
    GGUF_TYPE_INT32: struct.Struct("<i"),
    GGUF_TYPE_FLOAT32: struct.Struct("<f"),
    GGUF_TYPE_BOOL: struct.Struct("<?"),
    GGUF_TYPE_UINT64: struct.Struct("<Q"),
    GGUF_TYPE_INT64: struct.Struct("<q"),
    GGUF_TYPE_FLOAT64: struct.Struct("<d"),
}

_U32 = struct.Struct("<I")
_U64 = struct.Struct("<Q")

# Common GGML tensor data types
GGML_TYPE_NAMES: dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    24: "I8",
    25: "I16",
    26: "I32",
    27: "I64",
    28: "F64",
    29: "IQ1_M",
    30: "BF16",
}


def ggml_type_name(type_id: int) -> str:
    """Return a human-readable GGML type name for a numeric type ID."""
    return GGML_TYPE_NAMES.get(type_id, f"UNKNOWN({type_id})")


@dataclass(frozen=True)
class TensorInfo:
    """Metadata for a single tensor in a GGUF v3 header."""

    name: str
    dimensions: tuple[int, ...]
    ggml_type: int
    offset: int

    @property
    def type_name(self) -> str:
        return ggml_type_name(self.ggml_type)


@dataclass(frozen=True)
class GGUFHeader:
    """Parsed GGUF v3 header."""

    version: int
    tensor_count: int
    metadata_kv_count: int
    metadata: dict[str, Any]
    tensors: tuple[TensorInfo, ...]

    def type_counts(self) -> dict[str, int]:
        counts = Counter(tensor.type_name for tensor in self.tensors)
        return dict(sorted(counts.items()))


@dataclass(frozen=True)
class FileSummary:
    """File-level and header-level summary for one GGUF artifact."""

    path: str
    size_bytes: int
    sha256: str
    version: int
    tensor_count: int
    metadata_kv_count: int
    type_counts: dict[str, int]


@dataclass(frozen=True)
class ComparisonResult:
    """Result of comparing two GGUF v3 files."""

    lhs: FileSummary
    rhs: FileSummary
    matches: bool
    mismatches: tuple[str, ...]


def _read_exact(stream: BinaryIO, size: int) -> bytes:
    data = stream.read(size)
    if len(data) != size:
        raise ValueError(f"Unexpected EOF: expected {size} bytes, got {len(data)}")
    return data


def _read_u32(stream: BinaryIO) -> int:
    return _U32.unpack(_read_exact(stream, 4))[0]


def _read_u64(stream: BinaryIO) -> int:
    return _U64.unpack(_read_exact(stream, 8))[0]


def _read_string(stream: BinaryIO) -> str:
    length = _read_u64(stream)
    raw = _read_exact(stream, length)
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Invalid UTF-8 in GGUF string: {exc}") from exc


def _read_value(stream: BinaryIO, value_type: int) -> Any:
    if value_type in _SCALAR_STRUCTS:
        fmt = _SCALAR_STRUCTS[value_type]
        return fmt.unpack(_read_exact(stream, fmt.size))[0]
    if value_type == GGUF_TYPE_STRING:
        return _read_string(stream)
    if value_type == GGUF_TYPE_ARRAY:
        elem_type = _read_u32(stream)
        count = _read_u64(stream)
        # Avoid materializing huge arrays (e.g. tokenizer vocabularies) in memory.
        if elem_type in _SCALAR_STRUCTS:
            elem_size = _SCALAR_STRUCTS[elem_type].size
            _read_exact(stream, elem_size * count)
            return f"<array[{count}] of type {elem_type}>"
        if elem_type == GGUF_TYPE_STRING:
            for _ in range(count):
                _read_string(stream)
            return f"<array[{count}] of string>"
        for _ in range(count):
            _read_value(stream, elem_type)
        return f"<array[{count}] of type {elem_type}>"
    raise ValueError(f"Unsupported GGUF metadata value type: {value_type}")


def read_gguf_header(path: Path | str) -> GGUFHeader:
    """Parse a GGUF v3 header (metadata KVs and tensor info table)."""
    file_path = Path(path)
    with file_path.open("rb") as stream:
        magic = _read_exact(stream, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Invalid GGUF magic {magic!r} in {file_path}")

        version = _read_u32(stream)
        if version != GGUF_VERSION:
            raise ValueError(
                f"Unsupported GGUF version {version} in {file_path}; expected {GGUF_VERSION}"
            )

        tensor_count = _read_u64(stream)
        metadata_kv_count = _read_u64(stream)

        metadata: dict[str, Any] = {}
        for _ in range(metadata_kv_count):
            key = _read_string(stream)
            value_type = _read_u32(stream)
            metadata[key] = _read_value(stream, value_type)

        tensors: list[TensorInfo] = []
        for _ in range(tensor_count):
            name = _read_string(stream)
            n_dims = _read_u32(stream)
            dims = tuple(_read_u64(stream) for _ in range(n_dims))
            ggml_type = _read_u32(stream)
            offset = _read_u64(stream)
            tensors.append(
                TensorInfo(
                    name=name,
                    dimensions=dims,
                    ggml_type=ggml_type,
                    offset=offset,
                )
            )

    return GGUFHeader(
        version=version,
        tensor_count=tensor_count,
        metadata_kv_count=metadata_kv_count,
        metadata=metadata,
        tensors=tuple(tensors),
    )


def file_sha256(path: Path | str, chunk_size: int = 1024 * 1024) -> str:
    """Compute the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def summarize_file(path: Path | str) -> tuple[FileSummary, GGUFHeader]:
    """Read GGUF header, byte size, and SHA-256 hash for a model file."""
    file_path = Path(path)
    header = read_gguf_header(file_path)
    summary = FileSummary(
        path=str(file_path),
        size_bytes=file_path.stat().st_size,
        sha256=file_sha256(file_path),
        version=header.version,
        tensor_count=header.tensor_count,
        metadata_kv_count=header.metadata_kv_count,
        type_counts=header.type_counts(),
    )
    return summary, header


def compare_gguf_models(lhs_path: Path | str, rhs_path: Path | str) -> ComparisonResult:
    """Compare two GGUF v3 files for identical tensor names, dimensions, and quant types."""
    lhs_summary, lhs_header = summarize_file(lhs_path)
    rhs_summary, rhs_header = summarize_file(rhs_path)

    mismatches: list[str] = []

    if lhs_header.tensor_count != rhs_header.tensor_count:
        mismatches.append(
            f"Tensor count mismatch: {lhs_header.tensor_count} vs {rhs_header.tensor_count}"
        )

    lhs_by_name = {t.name: t for t in lhs_header.tensors}
    rhs_by_name = {t.name: t for t in rhs_header.tensors}

    if len(lhs_by_name) != len(lhs_header.tensors):
        mismatches.append(f"Duplicate tensor names in {lhs_summary.path}")
    if len(rhs_by_name) != len(rhs_header.tensors):
        mismatches.append(f"Duplicate tensor names in {rhs_summary.path}")

    for name in sorted(lhs_by_name.keys() - rhs_by_name.keys()):
        mismatches.append(f"Missing tensor in {rhs_summary.path}: {name}")
    for name in sorted(rhs_by_name.keys() - lhs_by_name.keys()):
        mismatches.append(f"Extra tensor in {rhs_summary.path}: {name}")

    lhs_order = [t.name for t in lhs_header.tensors]
    rhs_order = [t.name for t in rhs_header.tensors]
    if set(lhs_order) == set(rhs_order) and lhs_order != rhs_order:
        mismatches.append("Tensor order differs between files")

    for name in lhs_order:
        rhs_tensor = rhs_by_name.get(name)
        if rhs_tensor is None:
            continue
        lhs_tensor = lhs_by_name[name]
        if lhs_tensor.dimensions != rhs_tensor.dimensions:
            mismatches.append(
                f"Dimension mismatch for {name}: "
                f"{list(lhs_tensor.dimensions)} vs {list(rhs_tensor.dimensions)}"
            )
        if lhs_tensor.ggml_type != rhs_tensor.ggml_type:
            mismatches.append(
                f"Quant type mismatch for {name}: "
                f"{lhs_tensor.type_name} vs {rhs_tensor.type_name}"
            )

    return ComparisonResult(
        lhs=lhs_summary,
        rhs=rhs_summary,
        matches=len(mismatches) == 0,
        mismatches=tuple(mismatches),
    )


def _format_text_report(result: ComparisonResult) -> str:
    lines: list[str] = []
    for label, info in (("LHS", result.lhs), ("RHS", result.rhs)):
        types_str = ", ".join(f"{k}={v}" for k, v in info.type_counts.items())
        lines.append(f"{label}: {info.path}")
        lines.append(f"  bytes: {info.size_bytes}")
        lines.append(f"  sha256: {info.sha256}")
        lines.append(
            f"  gguf_v{info.version}: tensors={info.tensor_count}, "
            f"metadata_kv={info.metadata_kv_count}"
        )
        lines.append(f"  quant_types: {types_str}")

    if result.matches:
        lines.append(
            "STATUS: MATCH "
            "(identical tensor names, order, dimensions, and exact quant types)"
        )
    else:
        lines.append(f"STATUS: MISMATCH ({len(result.mismatches)} issue(s))")
        for issue in result.mismatches:
            lines.append(f"  - {issue}")
    return "\n".join(lines)


def _to_json_dict(result: ComparisonResult) -> dict[str, Any]:
    return {
        "lhs": result.lhs.__dict__,
        "rhs": result.rhs.__dict__,
        "matches": result.matches,
        "mismatches": list(result.mismatches),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify two GGUF v3 files share tensor names, dimensions, and quant types."
    )
    parser.add_argument("lhs", type=Path, help="First GGUF v3 file (e.g. q4.gguf)")
    parser.add_argument("rhs", type=Path, help="Second GGUF v3 file (e.g. q4cal.gguf)")
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit comparison report as JSON.",
    )
    args = parser.parse_args(argv)

    try:
        result = compare_gguf_models(args.lhs, args.rhs)
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(_to_json_dict(result), indent=2))
    else:
        print(_format_text_report(result))

    return 0 if result.matches else 1


if __name__ == "__main__":
    raise SystemExit(main())
