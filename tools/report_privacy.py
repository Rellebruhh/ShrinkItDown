"""Detect common local identifiers and non-text artifacts in report exports."""
import os
from pathlib import Path
import re

FORBIDDEN_SUFFIXES = (".gguf", ".safetensors", ".sid", ".ckpt", ".pt", ".log", ".bin", ".tar.gz")
PRIVATE_PATTERNS = (
    re.compile(r"/home/[^/\s\"']+"),
    re.compile(r"/Users/[^/\s\"']+"),
    re.compile(r"[A-Za-z]:\\Users\\[^\\\s\"']+"),
    re.compile(r"\b(?:device_serial|serial_number|adb_serial|hostname|username)\b", re.IGNORECASE),
    re.compile(r"\buno-f16-", re.IGNORECASE),
    re.compile(r"\barduino\b", re.IGNORECASE),
    *(re.compile(re.escape(term), re.IGNORECASE) for term in os.getenv("SID_PRIVATE_TERMS", "").split(",") if term),
)


def scan_public_tree(out_dir: Path, *, source_user: str = "") -> None:
    # Only new exports originate from this account. A reader's login may be an
    # ordinary word in the archive (e.g. GitHub Actions uses "runner").
    current_user = source_user
    extra_user_re = (
        re.compile(rf"\b{re.escape(current_user)}\b", re.IGNORECASE)
        if len(current_user) >= 4
        else None
    )
    for path in sorted(out_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(out_dir).as_posix()
        lower = rel.lower()
        if any(lower.endswith(suffix) for suffix in FORBIDDEN_SUFFIXES):
            raise ValueError(f"forbidden artifact in public report tree: {rel}")
        text = path.read_text(encoding="utf-8")
        for pattern in PRIVATE_PATTERNS:
            match = pattern.search(text)
            if match:
                raise ValueError(f"private/device string {match.group(0)!r} found in {rel}")
        if extra_user_re:
            match = extra_user_re.search(text)
            if match:
                raise ValueError(f"current username {match.group(0)!r} found in {rel}")
