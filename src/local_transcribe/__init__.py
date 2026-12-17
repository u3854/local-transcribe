"""local-transcribe package entrypoint."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import re


def _resolve_version() -> str:
    try:
        return version("local-transcribe")
    except PackageNotFoundError:
        pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
        if pyproject.is_file():
            m = re.search(r'^version\s*=\s*"([^"]+)"', pyproject.read_text(encoding="utf-8"), re.M)
            if m:
                return m.group(1)
    return "0.2.0"


__version__ = _resolve_version()

from local_transcribe.cli import main

__all__ = ["__version__", "main"]
