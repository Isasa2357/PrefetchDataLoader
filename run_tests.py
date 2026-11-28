"""Run tests in an existing virtual environment without installing anything."""

import argparse
from pathlib import Path
import subprocess
import sys

from _env_paths import ROOT, environment_path, is_venv, venv_python


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--venv", type=Path, help="environment path (default: UV_PROJECT_ENVIRONMENT or .venv)")
    args = parser.parse_args(argv)
    venv = environment_path(args.venv).resolve()
    if not is_venv(venv):
        parser.error(f"no valid virtual environment found at {venv}; run setup_env.py separately")

    try:
        result = subprocess.run(
            [str(venv_python(venv)), "-m", "unittest", "discover", "-s", "tests", "-v"],
            cwd=ROOT,
        )
        return result.returncode if result.returncode >= 0 else 1
    except OSError as exc:
        print(f"Test execution failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
