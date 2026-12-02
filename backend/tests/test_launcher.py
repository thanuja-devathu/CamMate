import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        shutil.copyfile(ROOT / "start.sh", self.root / "start.sh")
        for folder in ("backend/app", "backend/tools", "backend/.venv/bin", "frontend/src", "frontend/dist",
                       "frontend/node_modules/vite/bin", "tools/ntfy"):
            (self.root / folder).mkdir(parents=True)
        shutil.copyfile(ROOT / "backend/tools/lifecycle.py", self.root / "backend/tools/lifecycle.py")
        (self.root / ".env").write_text("")
        (self.root / "backend/requirements.txt").write_text("")
        (self.root / "backend/.venv/.installed").touch()
        (self.root / "backend/.venv/.yolo_installed").touch()
        (self.root / "backend/.venv/bin/python").symlink_to(sys.executable)
        (self.root / "tools/ntfy/ntfy").symlink_to("/bin/false")
        (self.root / "frontend/index.html").write_text("")
        (self.root / "frontend/package.json").write_text("{}")
        (self.root / "frontend/dist/index.html").write_text("built")
        (self.root / "backend/app/__init__.py").write_text("")
        self.marker = self.root / "must-not-execute"
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        self.config = {
            "app_env": "production", "host": "127.0.0.1", "port": self.port, "frontend_host": "127.0.0.1",
            "frontend_port": self.port, "ollama_url": f"http://127.0.0.1:{self.port}",
            "ollama_model": f"literal-$(touch {self.marker})-'quoted'",
            "yolo_enabled": 0, "ntfy_enabled": 0, "ntfy_local": 0,
            "ntfy_port": self.port, "ntfy_server_url": f"http://127.0.0.1:{self.port}",
            "ntfy_public_url": f"http://127.0.0.1:{self.port}", "ntfy_ios_relay": 0,
            "log_dir": str(self.root / "logs"), "log_max_mb": 1, "log_backup_count": 2,
            "face_restore_enabled": 0,
        }
        (self.root / "backend/uvicorn.py").write_text(
            "import json, os, sys\n"
            "from pathlib import Path\n"
            "Path('../backend-start.json').write_text(json.dumps({'cwd': os.getcwd(), 'args': sys.argv}))\n"
        )
        self.env = {**os.environ, "ALLOW_ROOT": "1"}

    def write_config(self, preflight_exit_code=0):
        """Stand in for app.preflight: print the settings in the order start.sh reads them (or fail like it does)."""
        values = "\n".join(str(value) for value in self.config.values())
        (self.root / "backend/app/preflight.py").write_text(
            "import sys\n"
            f"if {preflight_exit_code}:\n"
            "    print('FATAL [preflight] PORT: Input should be less than or equal to 65535', file=sys.stderr)\n"
            f"    sys.exit({preflight_exit_code})\n"
            f"print({values!r})\n"
        )

    def run_launcher(self, preflight_exit_code=0):
        self.write_config(preflight_exit_code)
        return subprocess.run(["bash", "start.sh"], cwd=self.root, env=self.env,
                              text=True, capture_output=True, timeout=15)

    def test_production_settings_are_literal_and_backend_path_is_absolute(self):
        result = self.run_launcher()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse(self.marker.exists())
        started = json.loads((self.root / "backend-start.json").read_text())
        self.assertEqual(started["cwd"], str(self.root / "backend"))
        self.assertIn(str(self.port), started["args"])
        log_text = (self.root / "logs/start.log").read_text()
        self.assertRegex(log_text, r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[+-]\d{4} INFO  \[start\] Starting in production mode")

    def test_invalid_configuration_stops_before_anything_starts_and_is_logged(self):
        result = self.run_launcher(preflight_exit_code=1)
        self.assertEqual(result.returncode, 1)
        self.assertIn("PORT: Input should be less than or equal to 65535", result.stderr)
        self.assertIn("FATAL", result.stderr)
        self.assertFalse((self.root / "backend-start.json").exists())
        self.assertIn("PORT: Input should be", (self.root / "logs/start.log").read_text())

    def test_unexpected_command_failure_is_reported_with_line_and_command(self):
        (self.root / "backend/requirements.txt").write_text("a-package-that-must-be-reinstalled\n")
        (self.root / "backend/.venv/bin/pip").write_text("#!/bin/sh\nexit 3\n")
        (self.root / "backend/.venv/bin/pip").chmod(0o755)
        result = self.run_launcher()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Installing backend dependencies failed", result.stderr)
        self.assertFalse((self.root / "backend-start.json").exists())

    def test_launcher_log_is_rotated_when_it_reaches_the_configured_size(self):
        (self.root / "logs").mkdir()
        (self.root / "logs/start.log").write_bytes(b"x" * (1024 * 1024))
        result = self.run_launcher()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual((self.root / "logs/start.log.1").stat().st_size, 1024 * 1024)
        self.assertLess((self.root / "logs/start.log").stat().st_size, 1024 * 1024)

    def test_local_ntfy_without_ios_relay_does_not_abort_launcher(self):
        self.config.update(ntfy_enabled=1, ntfy_local=1)
        result = self.run_launcher()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("ntfy: failed to start", result.stdout)
        self.assertTrue((self.root / "backend-start.json").exists())
        self.assertNotIn("upstream-base-url", (self.root / "data/ntfy/server.yml").read_text())

    def test_port_conflict_leaves_existing_listener_running(self):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            self.config["port"] = listener.getsockname()[1]
            result = self.run_launcher()
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("already in use", result.stderr)
            with socket.create_connection(listener.getsockname(), timeout=1):
                pass
        self.assertFalse((self.root / "backend-start.json").exists())

    def test_start_status_and_stop_manage_the_actual_launcher_and_backend(self):
        self.write_config()
        (self.root / "backend/uvicorn.py").write_text(
            "import os, time\n"
            "from pathlib import Path\n"
            "Path('../backend-pid').write_text(str(os.getpid()))\n"
            "while True: time.sleep(1)\n"
        )
        process = subprocess.Popen(["bash", "start.sh", "start"], cwd=self.root, env=self.env,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            marker = self.root / "backend-pid"
            deadline = time.monotonic() + 10
            while not marker.exists() and time.monotonic() < deadline and process.poll() is None:
                time.sleep(0.05)
            self.assertTrue(marker.exists(), "Backend fixture did not start")
            backend_pid = int(marker.read_text())
            status = subprocess.run(["bash", "start.sh", "status"], cwd=self.root,
                                    capture_output=True, text=True, timeout=5)
            self.assertEqual(status.returncode, 0, status.stderr)
            stopped = subprocess.run(["bash", "start.sh", "stop"], cwd=self.root,
                                     capture_output=True, text=True, timeout=20)
            self.assertEqual(stopped.returncode, 0, stopped.stderr)
            process.wait(timeout=5)
            self.assertFalse((Path("/proc") / str(backend_pid)).exists())
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=10)

    @unittest.skipUnless(hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal"),
                         "Linux pidfd support is required")
    def test_stop_reports_a_child_that_refuses_to_exit(self):
        self.write_config()
        (self.root / "backend/uvicorn.py").write_text(
            "import os, signal, time\n"
            "from pathlib import Path\n"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            "Path('../backend-pid').write_text(str(os.getpid()))\n"
            "while True: time.sleep(1)\n"
        )
        process = subprocess.Popen(["bash", "start.sh", "start"], cwd=self.root, env=self.env,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        pidfd = None
        try:
            marker = self.root / "backend-pid"
            deadline = time.monotonic() + 10
            while not marker.exists() and time.monotonic() < deadline and process.poll() is None:
                time.sleep(0.05)
            self.assertTrue(marker.exists(), "Backend fixture did not start")
            pidfd = os.pidfd_open(int(marker.read_text()))
            stopped = subprocess.run(["bash", "start.sh", "stop"], cwd=self.root,
                                     capture_output=True, text=True, timeout=20)
            self.assertNotEqual(stopped.returncode, 0)
            self.assertIn("clean shutdown", stopped.stderr)
            self.assertTrue((self.root / "data/.cammate-launcher.json").exists())
        finally:
            if pidfd is not None:
                try:
                    signal.pidfd_send_signal(pidfd, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                os.close(pidfd)
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=10)

    @unittest.skipUnless(shutil.which("node") and shutil.which("npm"), "dev launcher needs Node.js")
    def test_dev_mode_cleans_up_only_its_vite_child(self):
        (self.root / "frontend/node_modules/vite/bin/vite.js").write_text(
            "require('node:fs').writeFileSync('../vite-pid', String(process.pid));"
            "setInterval(() => {}, 1000);"
        )
        (self.root / "backend/uvicorn.py").write_text("import time\ntime.sleep(0.5)\n")
        self.config["app_env"] = "development"
        result = self.run_launcher()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        marker = self.root / "vite-pid"
        pid = int(marker.read_text())
        for _ in range(50):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.02)
        else:
            self.fail(f"Launcher left its own Vite child {pid} running")


if __name__ == "__main__":
    unittest.main()
