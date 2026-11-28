"""Create or reuse a virtual environment and install project dependencies."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys

from _env_paths import ROOT, environment_path, is_venv, venv_python


def _run(command: list[str]) -> None:
    subprocess.run(command, cwd=ROOT, check=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", help="Python version for a new environment (default: .python-version)")
    parser.add_argument("--venv", type=Path, help="environment path (default: UV_PROJECT_ENVIRONMENT or .venv)")
    parser.add_argument("--torch-backend", default="auto", help="uv PyTorch backend (auto, cpu, xpu, cu128, etc.)")
    parser.add_argument("--recreate", action="store_true", help="replace an existing environment (deletes its contents)")
    args = parser.parse_args(argv)

    path = environment_path(args.venv)
    if path.is_symlink() and args.recreate:
        parser.error("cannot recreate a symbolic-link environment; choose a different --venv")
    venv = path.resolve()
    if venv == ROOT or venv in ROOT.parents:
        parser.error("the environment cannot be the repository or one of its parents")
    existing = is_venv(venv)
    if (path.exists() or path.is_symlink()) and not existing:
        parser.error("the environment path already exists and is not a valid virtual environment")
    if existing and args.recreate and Path(sys.prefix).resolve() == venv:
        parser.error("cannot recreate the environment running this script; use an external Python")
    if existing and not args.recreate and args.python is not None:
        parser.error("--python is for new environments; omit it to reuse the existing one")

    uv = shutil.which("uv")
    if uv is None:
        parser.error("uv is required on PATH: https://docs.astral.sh/uv/getting-started/installation/")

    try:
        if not existing or args.recreate:
            version = args.python or (ROOT / ".python-version").read_text().strip()
            command = [uv, "venv", "--python", version]
            if existing:
                command.append("--clear")
            _run([*command, str(venv)])
        else:
            print(f"Reusing existing environment: {venv}", flush=True)

        # Normal pip-style install keeps compatible installed packages, unlike sync.
        # A different backend requires a new environment or explicit recreation.
        _run([uv, "pip", "install", "--python", str(venv_python(venv)),
              f"--torch-backend={args.torch_backend}", "-e", f"{ROOT}[test]"])
        print(f"Environment ready: {venv}", flush=True)
    except subprocess.CalledProcessError as exc:
        return exc.returncode if exc.returncode > 0 else 1
    except OSError as exc:
        print(f"Environment setup failed: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
