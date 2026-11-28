"""Shared virtual-environment path handling; no environment modifications."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def environment_path(venv: Path | None) -> Path:
    # Follow uv's project environment convention, not an unrelated active venv.
    path = venv if venv is not None else Path(os.environ.get("UV_PROJECT_ENVIRONMENT") or ".venv")
    return ROOT / path.expanduser()


def venv_python(venv: Path, platform: str = os.name) -> Path:
    return venv / "Scripts" / "python.exe" if platform == "nt" else venv / "bin" / "python"


def is_venv(venv: Path) -> bool:
    return (venv / "pyvenv.cfg").is_file() and venv_python(venv).is_file()
