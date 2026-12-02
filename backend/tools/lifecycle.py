"""Track and signal only the launcher started from this checkout."""

import fcntl
import json
import os
from pathlib import Path
import select
import signal
import sys
import time
from contextlib import contextmanager

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "data"
RECORD = RUNTIME / ".cammate-launcher.json"
LOCK = RUNTIME / ".cammate-launcher.lock"


class LifecycleError(RuntimeError):
    pass


@contextmanager
def locked(create: bool):
    if RUNTIME.is_symlink() or (RUNTIME.exists() and not RUNTIME.is_dir()):
        raise LifecycleError("The launcher data directory must be a real directory, not a symlink.")
    if not RUNTIME.exists():
        if not create:
            yield False
            return
        RUNTIME.mkdir()
    fd = os.open(LOCK, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if RECORD.is_symlink():
            raise LifecycleError("The launcher record cannot be a symlink.")
        yield True


def process_start(pid: int) -> str | None:
    try:
        fields = (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
        return None if fields[0] == "Z" else fields[19]
    except FileNotFoundError:
        return None


def read_record() -> dict | None:
    if not RECORD.exists():
        return None
    try:
        record = json.loads(RECORD.read_text())
        if (type(record["pid"]) is not int or record["pid"] <= 1
                or not isinstance(record["start"], str) or not record["start"].isdigit()
                or not isinstance(record["boot_id"], str)
                or type(record.get("shutdown_failed", False)) is not bool):
            raise ValueError
        return record
    except (OSError, ValueError, KeyError, TypeError):
        raise LifecycleError("The launcher record is invalid; refusing to signal any process.") from None


def matches(record: dict) -> bool:
    if Path("/proc/sys/kernel/random/boot_id").read_text().strip() != record["boot_id"]:
        return False
    pid = record["pid"]
    if process_start(pid) != record["start"]:
        return False
    proc = Path("/proc") / str(pid)
    try:
        args = proc.joinpath("cmdline").read_bytes().split(b"\0")
        cwd = proc.joinpath("cwd").resolve(strict=True)
        return (proc.stat().st_uid == os.getuid() and cwd == ROOT
                and (cwd / os.fsdecode(args[1])).resolve(strict=True) == ROOT / "start.sh")
    except (OSError, IndexError):
        return False


def register(pid: int) -> None:
    if pid != os.getppid() or pid <= 1:
        raise LifecycleError("Only the parent launcher can register itself.")
    proc = Path("/proc") / str(pid)
    try:
        args = proc.joinpath("cmdline").read_bytes().split(b"\0")
        cwd = proc.joinpath("cwd").resolve(strict=True)
        script = (cwd / os.fsdecode(args[1])).resolve(strict=True)
        start = process_start(pid)
    except (OSError, IndexError):
        raise LifecycleError("Cannot verify the launcher process.") from None
    if cwd != ROOT or script != ROOT / "start.sh" or start is None or proc.stat().st_uid != os.getuid():
        raise LifecycleError("Cannot verify the launcher process.")
    record = {"pid": pid, "start": start,
              "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip()}
    with locked(create=True):
        previous = read_record()
        if previous is not None:
            if matches(previous):
                raise LifecycleError(f"CamMate launcher is already running (PID {previous['pid']}).")
            raise LifecycleError("The previous launcher did not shut down cleanly; inspect its processes before "
                                 "removing the stale launcher record.")
        fd = os.open(RECORD, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "w") as file:
            json.dump(record, file)
            file.flush()
            os.fsync(file.fileno())


def unregister(pid: int, failed: bool = False) -> None:
    if pid != os.getppid() or pid <= 1:
        raise LifecycleError("Only the parent launcher can unregister itself.")
    with locked(create=False) as available:
        if not available:
            return
        record = read_record()
        if record is not None and record["pid"] == pid and matches(record):
            if failed:
                record["shutdown_failed"] = True
                fd = os.open(RECORD, os.O_WRONLY | os.O_TRUNC | os.O_NOFOLLOW)
                with os.fdopen(fd, "w") as file:
                    json.dump(record, file)
                    file.flush()
                    os.fsync(file.fileno())
            else:
                RECORD.unlink()


def status() -> bool:
    with locked(create=False) as available:
        record = read_record() if available else None
        if record is not None and matches(record):
            print(f"CamMate launcher is running (PID {record['pid']}).")
            return True
        if record is not None:
            raise LifecycleError("The previous launcher did not shut down cleanly; inspect its processes and logs.")
        print("CamMate launcher is not running.")
        return False


def stop() -> None:
    if not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
        raise LifecycleError("Safe stop requires Linux pidfd support; no process was signaled.")
    with locked(create=False) as available:
        record = read_record() if available else None
        if record is None:
            print("CamMate launcher is not running.")
            return
        if not matches(record):
            raise LifecycleError("The previous launcher did not shut down cleanly; inspect its processes and logs.")
        try:
            pidfd = os.pidfd_open(record["pid"])
        except ProcessLookupError:
            print("CamMate launcher is not running.")
            return
        try:
            if not matches(record):
                raise LifecycleError("Launcher identity changed; no process was signaled.")
            try:
                signal.pidfd_send_signal(pidfd, signal.SIGTERM)
            except ProcessLookupError:
                print("CamMate launcher is not running.")
                return
        finally:
            os.close(pidfd)
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        if not matches(record):
            with locked(create=False) as available:
                if available and read_record() is not None:
                    raise LifecycleError("The launcher exited without a confirmed clean shutdown; inspect its logs.")
            print("CamMate launcher stopped.")
            return
        time.sleep(0.1)
    raise LifecycleError("Launcher did not stop within 15 seconds; check its processes and logs.")


def stop_child(pid: int) -> None:
    if pid <= 1 or not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
        raise LifecycleError("Safe child shutdown requires Linux pidfd support.")
    with locked(create=False) as available:
        record = read_record() if available else None
        if record is None or record["pid"] != os.getppid() or not matches(record):
            raise LifecycleError("Only the registered launcher can stop its children.")
        try:
            pidfd = os.pidfd_open(pid)
        except ProcessLookupError:
            return
        try:
            proc = Path("/proc") / str(pid)
            try:
                fields = proc.joinpath("stat").read_text().rsplit(")", 1)[1].split()
                if fields[0] == "Z":
                    return
                if int(fields[1]) != os.getppid() or proc.stat().st_uid != os.getuid():
                    raise LifecycleError(f"PID {pid} is not a child of this launcher; no signal was sent.")
                signal.pidfd_send_signal(pidfd, signal.SIGTERM)
                poller = select.poll()
                poller.register(pidfd, select.POLLIN)
                if not poller.poll(4000):
                    raise LifecycleError(f"Child PID {pid} did not stop within 4 seconds.")
            except ProcessLookupError:
                return
        finally:
            os.close(pidfd)


def main() -> int:
    try:
        if sys.argv[1:] == ["status"]:
            return 0 if status() else 3
        if sys.argv[1:] == ["stop"]:
            stop()
            return 0
        if len(sys.argv) == 3 and sys.argv[1] in {"register", "unregister", "stop-child"}:
            pid = int(sys.argv[2])
            {"register": register, "unregister": unregister, "stop-child": stop_child}[sys.argv[1]](pid)
            return 0
        if len(sys.argv) == 4 and sys.argv[1] == "unregister" and sys.argv[3] == "failed":
            unregister(int(sys.argv[2]), failed=True)
            return 0
        raise LifecycleError("Invalid launcher lifecycle command.")
    except (LifecycleError, OSError, ValueError) as error:
        print(f"CamMate lifecycle error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
