"""Launch the performance benchmark in an existing environment."""
import argparse
from pathlib import Path
import subprocess
import sys

from _env_paths import ROOT, environment_path, is_venv, venv_python


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--venv", type=Path)
    args, remaining = parser.parse_known_args(argv)
    venv = environment_path(args.venv).resolve()
    if not is_venv(venv):
        parser.error(f"no valid virtual environment at {venv}; run setup_env.py separately")
    try:
        result = subprocess.run(
            [str(venv_python(venv)), "-m", "benchmarks.train", *remaining], cwd=ROOT
        )
        return max(1, result.returncode) if result.returncode else 0
    except OSError as exc:
        print(f"Benchmark execution failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
