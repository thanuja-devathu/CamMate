"""Conservative cleanup of expired, protected snapshot references and files."""

import asyncio
import errno
import fcntl
import hashlib
import json
import logging
import os
import stat
import time
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol
from uuid import uuid4

from repositories.interfaces import RepositoryError
from services.tracking.models import utc_timestamp

log = logging.getLogger("snapshot-cleanup")
_QUARANTINE = ".cammate-cleanup-quarantine"
_AUDIT = ".cammate-cleanup.audit.jsonl"
_PREFIX = "/api/snapshots/weapon/"


class SnapshotCleanupError(RepositoryError):
    """Snapshot cleanup could not safely complete."""


@dataclass(frozen=True)
class SnapshotReference:
    path: str
    event_time: datetime
    active_session: bool = False


class SnapshotTransaction(Protocol):
    def references(self) -> list[SnapshotReference]: ...

    def clear_expired(self, paths: tuple[str, ...], activation: datetime, cutoff: datetime) -> int: ...


class SnapshotReferenceRepository(Protocol):
    def transaction(self) -> AbstractContextManager[SnapshotTransaction]: ...


@dataclass(frozen=True)
class SnapshotCleanupResult:
    dry_run: bool
    files: int
    references: int
    missing: int
    orphans: int
    audit: tuple[dict[str, str], ...]


class SnapshotCleanupService:
    """Stage removals before committing references; recover interrupted stages on the next run."""

    def __init__(self, root: Path, repository: SnapshotReferenceRepository, *, retries: int = 3):
        if retries < 1:
            raise ValueError("Snapshot cleanup retries must be positive.")
        if not root.is_absolute():
            raise ValueError("Snapshot cleanup root must be absolute.")
        self._root = root.resolve()
        if self._root in (Path("/"), Path.home().resolve()):
            raise ValueError("Snapshot cleanup root must be a dedicated directory.")
        self._repository = repository
        self._retries = retries

    def resolve(self, value: str) -> Path:
        if not isinstance(value, str) or not value:
            raise ValueError("Snapshot reference is empty.")
        if value.startswith(_PREFIX):
            value = value[len(_PREFIX):]
        path = Path(value)
        if ".." in path.parts or path.name in ("", ".", ".."):
            raise ValueError("Snapshot reference contains parent traversal.")
        candidate = path if path.is_absolute() else self._root / path
        if candidate.parent != self._root:
            raise ValueError("Snapshot reference is outside the configured root.")
        if candidate.resolve() != candidate:
            raise ValueError("Snapshot reference is a symlink or escapes the configured root.")
        if candidate.name.startswith(".") or len(candidate.name.encode()) > 180:
            raise ValueError("Snapshot filename is not eligible for cleanup.")
        return candidate

    async def run(self, activation: datetime, cutoff: datetime, *, dry_run: bool = True) -> SnapshotCleanupResult:
        activation = utc_timestamp(activation, "activation")
        cutoff = utc_timestamp(cutoff, "cutoff")
        cutoff = max(cutoff, activation)
        return await asyncio.to_thread(self._run, activation, cutoff, dry_run)

    def read_audit(self) -> list[dict[str, str]]:
        root_fd = None
        descriptor = None
        try:
            root_fd = self._open_root()
            try:
                descriptor = os.open(_AUDIT, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=root_fd)
            except FileNotFoundError:
                return []
            info = os.fstat(descriptor)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_mode & 0o077:
                raise SnapshotCleanupError("Snapshot audit file is not private and regular.")
            start = max(0, info.st_size - 262144)
            os.lseek(descriptor, start, os.SEEK_SET)
            with os.fdopen(descriptor, "r", encoding="utf-8") as audit_file:
                descriptor = None
                if start:
                    audit_file.readline()
                lines = audit_file.readlines()[-200:]
            records = []
            allowed = {"cleanup_started", "cleanup_completed", "expired_file", "missing",
                       "orphan_retained", "restored", "deleted"}
            for line in lines:
                item = json.loads(line)
                if not isinstance(item, dict):
                    raise SnapshotCleanupError("Snapshot audit contains an invalid entry.")
                action, stamp, digest = item.get("action"), item.get("time"), item.get("snapshot_hash")
                if action not in allowed or not isinstance(stamp, str):
                    raise SnapshotCleanupError("Snapshot audit contains an invalid entry.")
                stamp = datetime.fromisoformat(stamp).isoformat()
                if digest is not None and (not isinstance(digest, str) or len(digest) != 64
                                           or any(c not in "0123456789abcdef" for c in digest)):
                    raise SnapshotCleanupError("Snapshot audit contains an invalid entry.")
                records.append({key: value for key, value in
                                (("time", stamp), ("action", action), ("snapshot_hash", digest))
                                if value is not None})
            return records
        except (OSError, ValueError, TypeError) as error:
            raise SnapshotCleanupError("Snapshot audit could not be read safely.") from error
        finally:
            if descriptor is not None:
                os.close(descriptor)
            if root_fd is not None:
                os.close(root_fd)

    def recovery_pending(self) -> bool:
        root_fd = quarantine_fd = None
        try:
            try:
                root_fd = self._open_root()
            except FileNotFoundError:
                return False
            try:
                quarantine_fd = os.open(_QUARANTINE, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                                        dir_fd=root_fd)
            except FileNotFoundError:
                return False
            with os.scandir(quarantine_fd) as entries:
                return next(entries, None) is not None
        except OSError as error:
            raise SnapshotCleanupError("Snapshot quarantine could not be inspected safely.") from error
        finally:
            if quarantine_fd is not None:
                os.close(quarantine_fd)
            if root_fd is not None:
                os.close(root_fd)

    def _retry(self, operation, *args, **kwargs):
        for attempt in range(self._retries):
            try:
                return operation(*args, **kwargs)
            except OSError as error:
                if error.errno not in (errno.EINTR, errno.EBUSY, errno.EAGAIN) or attempt + 1 == self._retries:
                    raise
                time.sleep(0.05 * (attempt + 1))

    def _open_root(self):
        descriptor = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
        try:
            for part in self._root.parts[1:]:
                child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=descriptor)
                os.close(descriptor)
                descriptor = child
            return descriptor
        except OSError:
            os.close(descriptor)
            raise

    def _reference_groups(self, references):
        groups: dict[str, list[SnapshotReference]] = {}
        for reference in references:
            value = reference.path
            if ".." in Path(value).parts:
                raise SnapshotCleanupError("Snapshot reference contains parent traversal.")
            if not (value.startswith(_PREFIX) or value.startswith(str(self._root) + "/")):
                # An unfamiliar reference with the same basename might point to this file.
                name = Path(value).name
                if name:
                    groups.setdefault(name, []).append(
                        SnapshotReference(value, reference.event_time, active_session=True)
                    )
                continue
            try:
                name = self.resolve(value).name
            except (OSError, ValueError) as error:
                raise SnapshotCleanupError("Unsafe protected snapshot reference; cleanup stopped.") from error
            groups.setdefault(name, []).append(reference)
        return groups

    @staticmethod
    def _audit(action: str, name: str) -> dict[str, str]:
        return {"action": action, "snapshot_hash": hashlib.sha256(name.encode()).hexdigest()}

    def _write_audit(self, descriptor, record):
        payload = (json.dumps({"time": datetime.now(timezone.utc).isoformat(), **record},
                              separators=(",", ":")) + "\n").encode()
        while payload:
            written = self._retry(os.write, descriptor, payload)
            if written <= 0:
                raise OSError("Snapshot audit write made no progress.")
            payload = payload[written:]
        self._retry(os.fsync, descriptor)

    def _run(self, activation: datetime, cutoff: datetime, dry_run: bool) -> SnapshotCleanupResult:
        staged: list[tuple[str, str]] = []
        audit: list[dict[str, str]] = []
        files = references = missing = orphans = 0
        root_fd = quarantine_fd = lock_fd = audit_fd = None
        try:
            try:
                root_fd = self._open_root()
            except FileNotFoundError:
                raise SnapshotCleanupError("Configured snapshot root is missing.") from None
            if not dry_run:
                lock_fd = os.open(".cammate-cleanup.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW,
                                  0o600, dir_fd=root_fd)
                self._retry(fcntl.flock, lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                audit_fd = os.open(_AUDIT, os.O_CREAT | os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW,
                                   0o600, dir_fd=root_fd)
                info = os.fstat(audit_fd)
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_mode & 0o077:
                    raise SnapshotCleanupError("Snapshot audit file is not private and regular.")
                self._write_audit(audit_fd, {"action": "cleanup_started"})
                try:
                    os.mkdir(_QUARANTINE, 0o700, dir_fd=root_fd)
                except FileExistsError:
                    pass
                quarantine_fd = os.open(_QUARANTINE, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                                        dir_fd=root_fd)
                self._recover(root_fd, quarantine_fd, audit)
            with self._repository.transaction() as transaction:
                groups = self._reference_groups(transaction.references())
                names = set()
                for entry in os.scandir(root_fd):
                    if entry.name.startswith(".") or not entry.is_file(follow_symlinks=False):
                        continue
                    names.add(entry.name)
                    if entry.name not in groups:
                        modified = datetime.fromtimestamp(entry.stat(follow_symlinks=False).st_mtime, timezone.utc)
                        if activation <= modified < cutoff:
                            orphans += 1
                            audit.append(self._audit("orphan_retained", entry.name))
                for name, items in groups.items():
                    expired = [item for item in items
                               if not item.active_session and activation <= item.event_time < cutoff]
                    if not expired:
                        continue
                    paths = tuple(dict.fromkeys(item.path for item in expired))
                    live = len(expired) != len(items)
                    if name not in names:
                        try:
                            os.stat(name, dir_fd=root_fd, follow_symlinks=False)
                        except FileNotFoundError:
                            missing += 1
                            audit.append(self._audit("missing", name))
                        else:
                            raise SnapshotCleanupError("Protected snapshot is not a regular file.")
                    elif not live:
                        info = os.stat(name, dir_fd=root_fd, follow_symlinks=False)
                        modified = datetime.fromtimestamp(info.st_mtime, timezone.utc)
                        if not activation <= modified < cutoff:
                            continue
                        if not dry_run:
                            target = f"{uuid4().hex}--{name}"
                            self._retry(os.rename, name, target, src_dir_fd=root_fd, dst_dir_fd=quarantine_fd)
                            staged.append((name, target))
                            moved = os.stat(target, dir_fd=quarantine_fd, follow_symlinks=False)
                            if not stat.S_ISREG(moved.st_mode) or (moved.st_dev, moved.st_ino) != (info.st_dev, info.st_ino):
                                raise SnapshotCleanupError("Protected snapshot changed during cleanup.")
                        files += 1
                        audit.append(self._audit("expired_file", name))
                    if not dry_run:
                        references += transaction.clear_expired(paths, activation, cutoff)
                    else:
                        references += len(expired)
            if not dry_run:
                self._recover(root_fd, quarantine_fd, audit)
            for record in audit:
                if audit_fd is not None:
                    self._write_audit(audit_fd, record)
                log.info("Snapshot cleanup audit action=%s snapshot_hash=%s", record["action"], record["snapshot_hash"])
            if audit_fd is not None:
                self._write_audit(audit_fd, {"action": "cleanup_completed"})
            return SnapshotCleanupResult(dry_run, files, references, missing, orphans, tuple(audit))
        except (OSError, ValueError, RepositoryError) as error:
            log.error("Snapshot cleanup failed: %s", type(error).__name__)
            if staged and root_fd is not None and quarantine_fd is not None:
                try:
                    self._restore_staged(root_fd, quarantine_fd, staged)
                except OSError as restore_error:
                    raise SnapshotCleanupError("Snapshot cleanup failed and staged evidence requires recovery.") from restore_error
            if isinstance(error, SnapshotCleanupError):
                raise
            raise SnapshotCleanupError(f"Snapshot cleanup failed: {type(error).__name__}.") from error
        finally:
            for descriptor in (audit_fd, quarantine_fd, lock_fd, root_fd):
                if descriptor is not None:
                    os.close(descriptor)

    def _restore_staged(self, root_fd, quarantine_fd, staged):
        for name, target in reversed(staged):
            try:
                os.stat(target, dir_fd=quarantine_fd, follow_symlinks=False)
            except FileNotFoundError:
                continue
            try:
                os.stat(name, dir_fd=root_fd, follow_symlinks=False)
            except FileNotFoundError:
                self._retry(os.rename, target, name, src_dir_fd=quarantine_fd, dst_dir_fd=root_fd)
            else:
                raise OSError("Snapshot recovery would overwrite an existing file.")

    def _recover(self, root_fd, quarantine_fd, audit):
        with self._repository.transaction() as transaction:
            groups = self._reference_groups(transaction.references())
            for entry in os.scandir(quarantine_fd):
                token, separator, name = entry.name.partition("--")
                if not separator or len(token) != 32 or not all(c in "0123456789abcdef" for c in token):
                    raise SnapshotCleanupError("Unexpected quarantine entry; manual inspection required.")
                self.resolve(name)
                if not entry.is_file(follow_symlinks=False):
                    raise SnapshotCleanupError("Unsafe quarantine entry; manual inspection required.")
                if name in groups:
                    self._restore_staged(root_fd, quarantine_fd, [(name, entry.name)])
                    audit.append(self._audit("restored", name))
                else:
                    self._retry(os.unlink, entry.name, dir_fd=quarantine_fd)
                    audit.append(self._audit("deleted", name))
