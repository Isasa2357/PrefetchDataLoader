import contextlib
import io
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import setup_env


class SetupEnvTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        (self.root / ".python-version").write_text("3.13\n")
        for patcher in (patch.object(setup_env, "ROOT", self.root),
                        patch.object(setup_env.shutil, "which", return_value="uv")):
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch.object(setup_env, "_run")
        self.run_command = patcher.start()
        self.addCleanup(patcher.stop)

    def create_fake_venv(self, name=".venv"):
        venv = self.root / name
        python = setup_env._venv_python(venv)
        python.parent.mkdir(parents=True)
        python.touch()
        (venv / "pyvenv.cfg").touch()
        return venv, python

    def test_platform_paths(self):
        venv = Path("env")
        self.assertEqual(setup_env._venv_python(venv, "nt"), venv / "Scripts" / "python.exe")
        self.assertEqual(setup_env._venv_python(venv, "posix"), venv / "bin" / "python")

    def test_setup_and_test(self):
        venv = self.root / ".venv"
        python = setup_env._venv_python(venv)
        self.assertEqual(setup_env.main(["--test"]), 0)
        self.assertEqual([c.args[0] for c in self.run_command.call_args_list], [
            ["uv", "venv", "--python", "3.13", str(venv)],
            ["uv", "pip", "install", "--python", str(python), "--torch-backend=auto", "-e", str(self.root)],
            [str(python), "-m", "unittest", "discover", "-s", "tests", "-v"],
        ])

    def test_recreate_with_explicit_backend(self):
        venv, python = self.create_fake_venv(".venv-xpu")
        self.assertEqual(setup_env.main(["--venv", ".venv-xpu", "--recreate", "--torch-backend=xpu", "--python", "3.12", "--test"]), 0)
        commands = [c.args[0] for c in self.run_command.call_args_list]
        self.assertEqual(commands[0], ["uv", "venv", "--python", "3.12", "--clear", str(venv)])
        self.assertIn("--torch-backend=xpu", commands[1])
        self.assertEqual(commands[2][0], str(python))

    def test_test_only_without_uv(self):
        _, python = self.create_fake_venv()
        with patch.object(setup_env.shutil, "which", return_value=None):
            self.assertEqual(setup_env.main(["--test-only"]), 0)
        self.run_command.assert_called_once_with([str(python), "-m", "unittest", "discover", "-s", "tests", "-v"])

    def test_existing_venv_protected(self):
        self.create_fake_venv()
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            setup_env.main([])
        self.run_command.assert_not_called()

    def test_non_venv_protected(self):
        (self.root / ".venv").mkdir()
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            setup_env.main(["--recreate"])
        self.run_command.assert_not_called()

    def test_failed_install_stops(self):
        self.run_command.side_effect = [None, subprocess.CalledProcessError(7, ["uv"])]
        self.assertEqual(setup_env.main(["--test"]), 7)
        self.assertEqual(self.run_command.call_count, 2)


if __name__ == "__main__":
    unittest.main()
