import contextlib
import io
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import _env_paths
import run_tests
import setup_env


class EnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        (self.root / ".python-version").write_text("3.13\n")
        for patcher in (patch.object(_env_paths, "ROOT", self.root),
                        patch.object(setup_env, "ROOT", self.root),
                        patch.object(run_tests, "ROOT", self.root),
                        patch.object(setup_env.shutil, "which", return_value="uv"),
                        patch.dict(os.environ, {"UV_PROJECT_ENVIRONMENT": ""})):
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch.object(setup_env, "_run")
        self.run_command = patcher.start()
        self.addCleanup(patcher.stop)

    def create_fake_venv(self, name=".venv"):
        venv = self.root / name
        python = _env_paths.venv_python(venv)
        python.parent.mkdir(parents=True)
        python.touch()
        (venv / "pyvenv.cfg").touch()
        return venv, python

    def install_command(self, python, backend="auto"):
        return ["uv", "pip", "install", "--python", str(python),
                f"--torch-backend={backend}", "-e", f"{self.root}[test]"]

    def test_platform_paths(self):
        venv = Path("env")
        self.assertEqual(_env_paths.venv_python(venv, "nt"), venv / "Scripts" / "python.exe")
        self.assertEqual(_env_paths.venv_python(venv, "posix"), venv / "bin" / "python")

    def test_new_environment_setup_only(self):
        venv = self.root / ".venv"
        self.assertEqual(setup_env.main([]), 0)
        self.assertEqual([c.args[0] for c in self.run_command.call_args_list], [
            ["uv", "venv", "--python", "3.13", str(venv)],
            self.install_command(_env_paths.venv_python(venv)),
        ])

    def test_existing_environment_reused(self):
        venv, python = self.create_fake_venv()
        marker = venv / "keep.txt"
        marker.write_text("keep")
        self.assertEqual(setup_env.main([]), 0)
        self.run_command.assert_called_once_with(self.install_command(python))
        self.assertEqual(marker.read_text(), "keep")

    def test_project_environment_variable_and_explicit_path(self):
        _, python = self.create_fake_venv(".venv-custom")
        _, explicit = self.create_fake_venv(".venv-explicit")
        with patch.dict(os.environ, {"UV_PROJECT_ENVIRONMENT": ".venv-custom"}):
            self.assertEqual(setup_env.main([]), 0)
            self.assertEqual(setup_env.main(["--venv", ".venv-explicit"]), 0)
        self.assertEqual([c.args[0] for c in self.run_command.call_args_list], [
            self.install_command(python), self.install_command(explicit),
        ])

    def test_recreate_with_explicit_backend(self):
        venv, python = self.create_fake_venv(".venv-xpu")
        self.assertEqual(setup_env.main(["--venv", ".venv-xpu", "--recreate", "--torch-backend=xpu", "--python", "3.12"]), 0)
        self.assertEqual([c.args[0] for c in self.run_command.call_args_list], [
            ["uv", "venv", "--python", "3.12", "--clear", str(venv)],
            self.install_command(python, "xpu"),
        ])

    def test_non_venv_protected(self):
        (self.root / ".venv").mkdir()
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            setup_env.main(["--recreate"])
        self.run_command.assert_not_called()

    def test_existing_python_not_replaced(self):
        self.create_fake_venv()
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            setup_env.main(["--python", "3.12"])
        self.run_command.assert_not_called()

    def test_failed_install_stops(self):
        self.run_command.side_effect = [None, subprocess.CalledProcessError(7, ["uv"])]
        self.assertEqual(setup_env.main([]), 7)
        self.assertEqual(self.run_command.call_count, 2)

    def test_run_tests_only_and_return_status(self):
        _, python = self.create_fake_venv(".venv-custom")
        with patch.dict(os.environ, {"UV_PROJECT_ENVIRONMENT": ".venv-custom"}), \
                patch.object(run_tests.subprocess, "run", return_value=subprocess.CompletedProcess([], 4)) as run:
            self.assertEqual(run_tests.main([]), 4)
        run.assert_called_once_with([str(python), "-m", "unittest", "discover", "-s", "tests", "-v"], cwd=self.root)
        self.run_command.assert_not_called()

    def test_run_tests_missing_environment_does_not_create(self):
        with patch.object(run_tests.subprocess, "run") as run, \
                contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            run_tests.main([])
        run.assert_not_called()
        self.assertFalse((self.root / ".venv").exists())
        self.run_command.assert_not_called()

    def test_setup_rejects_test_flags(self):
        for flag in ("--test", "--test-only"):
            with self.subTest(flag=flag), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                setup_env.main([flag])
        self.run_command.assert_not_called()


if __name__ == "__main__":
    unittest.main()
