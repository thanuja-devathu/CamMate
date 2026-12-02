import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import time
import unittest


@unittest.skipUnless(hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal"),
                     "Linux pidfd support is required")
class LifecycleTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        tools = self.root / "backend" / "tools"
        tools.mkdir(parents=True)
        shutil.copy2(Path(__file__).resolve().parents[1] / "tools" / "lifecycle.py", tools)
        (self.root / "start.sh").write_text(
            "#!/usr/bin/env bash\n"
            "python3 backend/tools/lifecycle.py register \"$$\" || exit 1\n"
            "sleep 30 &\n"
            "child=$!\n"
            "echo \"$child\" > child.pid\n"
            "trap 'python3 backend/tools/lifecycle.py stop-child \"$child\"; wait \"$child\"; "
            "python3 backend/tools/lifecycle.py unregister \"$$\"; exit 0' TERM\n"
            "while :; do sleep 0.1; done\n"
        )

    def command(self, *args):
        return subprocess.run(["python3", "backend/tools/lifecycle.py", *args], cwd=self.root,
                              capture_output=True, text=True, timeout=20)

    def start_launcher(self):
        process = subprocess.Popen(["bash", "start.sh"], cwd=self.root,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        self.addCleanup(self.end_process, process)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if self.command("status").returncode == 0:
                return process
            if process.poll() is not None:
                self.fail(f"Fixture launcher failed: {process.stderr.read().decode()}")
            time.sleep(0.05)
        self.fail("Fixture launcher did not register")

    @staticmethod
    def end_process(process):
        if process.poll() is None:
            process.terminate()
        process.wait(timeout=5)
        if process.stderr:
            process.stderr.close()

    def test_start_is_exclusive_and_stop_signals_only_the_launcher(self):
        self.assertEqual(self.command("status").returncode, 3)
        self.assertFalse((self.root / "data").exists())
        first = self.start_launcher()
        deadline = time.monotonic() + 5
        while not (self.root / "child.pid").exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        child = int((self.root / "child.pid").read_text())
        second = subprocess.run(["bash", "start.sh"], cwd=self.root, capture_output=True, text=True, timeout=5)
        self.assertNotEqual(second.returncode, 0)
        self.assertIn("already running", second.stderr)
        self.assertEqual(self.command("stop").returncode, 0)
        self.assertEqual(first.wait(timeout=5), 0)
        self.assertFalse((Path("/proc") / str(child)).exists())
        self.assertEqual(self.command("status").returncode, 3)

    def test_forged_record_cannot_signal_unrelated_process(self):
        unrelated = subprocess.Popen(["sleep", "30"])
        self.addCleanup(self.end_process, unrelated)
        data = self.root / "data"
        data.mkdir()
        start = (Path("/proc") / str(unrelated.pid) / "stat").read_text().rsplit(")", 1)[1].split()[19]
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        (data / ".cammate-launcher.json").write_text(
            json.dumps({"pid": unrelated.pid, "start": start, "boot_id": boot})
        )
        self.assertNotEqual(self.command("stop").returncode, 0)
        self.assertIsNone(unrelated.poll())
        self.assertNotEqual(self.command("stop-child", str(unrelated.pid)).returncode, 0)
        self.assertIsNone(unrelated.poll())

    def test_invalid_record_refuses_to_signal(self):
        data = self.root / "data"
        data.mkdir()
        (data / ".cammate-launcher.json").write_text("not json")
        result = self.command("stop")
        self.assertEqual(result.returncode, 1)
        self.assertIn("invalid", result.stderr)


if __name__ == "__main__":
    unittest.main()
