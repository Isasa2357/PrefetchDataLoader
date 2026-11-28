"""Create a test environment using uv without project synchronization."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parent


def _venv_python(venv: Path, platform: str = os.name) -> Path:
    if platform == "nt":
        return venv / "Scripts" / "python.exe"
    return venv / "bin" / "python"


def _run(command: list[str]) -> None:
    subprocess.run(command, cwd=ROOT, check=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", default=(ROOT / ".python-version").read_text().strip(),
                        help="Python version for the new virtual environment")
    parser.add_argument("--venv", type=Path, default=Path(".venv"),
                        help="environment path (relative paths are relative to the repository)")
    parser.add_argument("--torch-backend", default="auto",
                        help="uv PyTorch backend (auto, cpu, xpu, cu128, etc.)")
    parser.add_argument("--recreate", action="store_true",
                        help="replace an existing virtual environment (deletes its contents)")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--test", action="store_true", help="run tests after installation")
    action.add_argument("--test-only", action="store_true", help="test an existing environment")
    args = parser.parse_args(argv)
    if args.test_only and args.recreate:
        parser.error("--test-only cannot be combined with --recreate")

    venv = ROOT / args.venv
    if venv.is_symlink():
        parser.error("the environment path must not be a symbolic link")
    venv = venv.resolve()
    if venv == ROOT or venv in ROOT.parents:
        parser.error("the environment cannot be the repository or one of its parents")
    python = _venv_python(venv)
    is_venv = (venv / "pyvenv.cfg").is_file() and python.is_file()

    try:
        if args.test_only:
            if not is_venv:
                parser.error("no virtual environment found; run setup first")
        else:
            uv = shutil.which("uv")
            if uv is None:
                parser.error("uv is required on PATH: https://docs.astral.sh/uv/getting-started/installation/")

            if venv.exists():
                if not is_venv:
                    parser.error("the environment path already exists and is not a valid virtual environment")
                if not args.recreate:
                    parser.error("environment already exists; use --test-only, --recreate or another --venv path")
                if Path(sys.prefix).resolve() == venv:
                    parser.error("cannot recreate the environment running this script; use an external Python")

            command = [uv, "venv", "--python", args.python]
            if args.recreate and is_venv:
                command.append("--clear")
            _run([*command, str(venv)])
            _run([uv, "pip", "install", "--python", str(python),
                  f"--torch-backend={args.torch_backend}", "-e", str(ROOT)])

        if args.test or args.test_only:
            _run([str(python), "-m", "unittest", "discover", "-s", "tests", "-v"])
        else:
            print(f"Environment created: {venv}", flush=True)
            print("Run this script with --test-only (and the same --venv) to test it.", flush=True)
    except subprocess.CalledProcessError as exc:
        return exc.returncode if exc.returncode > 0 else 1
    except OSError as exc:
        print(f"Environment setup failed: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
