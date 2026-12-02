import errno
import os
import tempfile
import unittest
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from repositories.interfaces import RepositoryError, RetentionResult
from services.history.retention import RetentionService
from services.history.snapshot_cleanup import (
    SnapshotCleanupError,
    SnapshotCleanupService,
    SnapshotReference,
)

NOW = datetime.now(timezone.utc)
ACTIVATION = NOW - timedelta(days=30)
CUTOFF = NOW - timedelta(days=7)
OLD = NOW - timedelta(days=10)
PREFIX = "/api/snapshots/weapon/"


class Store:
    def __init__(self, references=()):
        self.items = list(references)
        self.fail_commit = False

    @contextmanager
    def transaction(self):
        before = list(self.items)
        self.changed = False
        try:
            yield self
            if self.fail_commit and self.changed:
                raise RepositoryError("transaction failed")
        except RepositoryError:
            self.items = before
            raise

    def references(self):
        return list(self.items)

    def clear_expired(self, paths, activation, cutoff):
        before = len(self.items)
        self.items = [
            item for item in self.items
            if not (item.path in paths and not item.active_session and activation <= item.event_time < cutoff)
        ]
        self.changed = True
        return before - len(self.items)


class SnapshotCleanupTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.name = f"{uuid4()}.jpg"
        self.path = self.root / self.name
        self.store = Store([SnapshotReference(PREFIX + self.name, OLD)])
        self.service = SnapshotCleanupService(self.root, self.store)

    def create_file(self, path=None, modified=OLD):
        path = path or self.path
        path.write_bytes(b"test evidence")
        os.utime(path, (modified.timestamp(), modified.timestamp()))

    async def test_valid_expired_file_and_reference_are_deleted(self):
        self.create_file()
        result = await self.service.run(ACTIVATION, CUTOFF, dry_run=False)
        self.assertEqual((result.files, result.references), (1, 1))
        self.assertFalse(self.path.exists())
        self.assertEqual(self.store.items, [])
        self.assertEqual({entry["action"] for entry in result.audit}, {"expired_file", "deleted"})
        self.assertNotIn(str(self.root), str(result.audit))
        audit_path = self.root / ".cammate-cleanup.audit.jsonl"
        self.assertIn('"action":"cleanup_completed"', audit_path.read_text())
        self.assertNotIn(self.name, audit_path.read_text())
        self.assertEqual(audit_path.stat().st_mode & 0o077, 0)
        self.assertEqual(self.service.read_audit()[-1]["action"], "cleanup_completed")
        self.assertNotIn(self.name, str(self.service.read_audit()))

    async def test_dry_run_changes_neither_files_nor_references(self):
        self.create_file()
        result = await self.service.run(ACTIVATION, CUTOFF)
        self.assertEqual((result.files, result.references), (1, 1))
        self.assertTrue(self.path.exists())
        self.assertEqual(len(self.store.items), 1)
        self.assertEqual(sorted(path.name for path in self.root.iterdir()), [self.name])

    async def test_missing_file_clears_only_expired_reference(self):
        result = await self.service.run(ACTIVATION, CUTOFF, dry_run=False)
        self.assertEqual((result.files, result.references, result.missing), (0, 1, 1))
        self.assertEqual(self.store.items, [])

    async def test_missing_root_fails_even_without_protected_references(self):
        service = SnapshotCleanupService(self.root / "missing", self.store)
        with self.assertRaises(SnapshotCleanupError):
            await service.run(ACTIVATION, CUTOFF, dry_run=False)
        self.store.items = [SnapshotReference("/api/snapshots/legacy.jpg", OLD)]
        with self.assertRaises(SnapshotCleanupError):
            await service.run(ACTIVATION, CUTOFF, dry_run=False)

    def test_traversal_and_outside_root_are_rejected(self):
        for value in ("../outside.jpg", PREFIX + "../outside.jpg", "/tmp/outside.jpg"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.service.resolve(value)
        with self.assertRaises(ValueError):
            SnapshotCleanupService(Path("/"), self.store)

    async def test_database_traversal_reference_stops_cleanup(self):
        self.create_file()
        self.store.items.append(SnapshotReference(f"../outside/{self.name}", OLD))
        with self.assertRaises(SnapshotCleanupError):
            await self.service.run(ACTIVATION, CUTOFF, dry_run=False)
        self.assertTrue(self.path.exists())

    async def test_symlink_escape_is_rejected_without_touching_target(self):
        with tempfile.TemporaryDirectory() as external:
            target = Path(external) / "evidence.jpg"
            target.write_bytes(b"outside")
            self.path.symlink_to(target)
            with self.assertRaises(SnapshotCleanupError):
                await self.service.run(ACTIVATION, CUTOFF, dry_run=False)
            self.assertEqual(target.read_bytes(), b"outside")
            self.assertTrue(self.path.is_symlink())
            self.assertEqual(len(self.store.items), 1)

    async def test_root_replaced_by_symlink_is_rejected(self):
        with tempfile.TemporaryDirectory() as external:
            original = self.root.with_name(self.root.name + "-original")
            self.root.rename(original)
            self.addCleanup(lambda: original.rename(self.root))
            self.root.symlink_to(external, target_is_directory=True)
            try:
                with self.assertRaises(SnapshotCleanupError):
                    await self.service.run(ACTIVATION, CUTOFF, dry_run=False)
            finally:
                self.root.unlink()

    async def test_orphan_is_reported_and_retained(self):
        self.store.items.clear()
        self.create_file()
        result = await self.service.run(ACTIVATION, CUTOFF, dry_run=False)
        self.assertEqual(result.orphans, 1)
        self.assertTrue(self.path.exists())
        self.assertEqual(result.audit[0]["action"], "orphan_retained")

    async def test_transient_rename_failure_is_retried(self):
        self.create_file()
        original = os.rename
        calls = 0

        def flaky(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls <= 2:
                raise OSError(errno.EAGAIN, "temporary")
            return original(*args, **kwargs)

        with patch("services.history.snapshot_cleanup.os.rename", side_effect=flaky):
            result = await self.service.run(ACTIVATION, CUTOFF, dry_run=False)
        self.assertEqual((result.files, calls), (1, 3))

    async def test_retries_are_bounded_and_permission_error_is_reported(self):
        self.create_file()
        for code, expected in ((errno.EAGAIN, 3), (errno.EACCES, 1)):
            with self.subTest(code=code), patch(
                "services.history.snapshot_cleanup.os.rename", side_effect=OSError(code, "failed")
            ) as rename:
                with self.assertRaises(SnapshotCleanupError):
                    await self.service.run(ACTIVATION, CUTOFF, dry_run=False)
                self.assertEqual(rename.call_count, expected)
            self.assertTrue(self.path.exists())
            self.assertEqual(len(self.store.items), 1)

    async def test_database_rollback_restores_staged_file(self):
        self.create_file()
        self.store.fail_commit = True
        with self.assertRaises(SnapshotCleanupError):
            await self.service.run(ACTIVATION, CUTOFF, dry_run=False)
        self.assertEqual(self.path.read_bytes(), b"test evidence")
        self.assertEqual(len(self.store.items), 1)

    async def test_retention_boundaries_and_shared_references_are_preserved(self):
        self.create_file()
        self.store.items.append(SnapshotReference(PREFIX + self.name, CUTOFF))
        self.store.items.append(SnapshotReference(PREFIX + self.name, ACTIVATION - timedelta(seconds=1)))
        result = await self.service.run(ACTIVATION, CUTOFF, dry_run=False)
        self.assertEqual((result.files, result.references), (0, 1))
        self.assertTrue(self.path.exists())
        self.assertEqual(len(self.store.items), 2)

    async def test_active_session_reference_keeps_shared_snapshot(self):
        self.create_file()
        self.store.items.append(SnapshotReference(PREFIX + self.name, OLD, active_session=True))
        result = await self.service.run(ACTIVATION, CUTOFF, dry_run=False)
        self.assertEqual((result.files, result.references), (0, 1))
        self.assertTrue(self.path.exists())
        self.assertEqual(len(self.store.items), 1)

    async def test_unrecognized_reference_with_same_basename_protects_file(self):
        self.create_file()
        self.store.items.append(SnapshotReference(f"snapshots/weapon/{self.name}", OLD))
        result = await self.service.run(ACTIVATION, CUTOFF, dry_run=False)
        self.assertEqual((result.files, result.references), (0, 1))
        self.assertTrue(self.path.exists())

    async def test_interrupted_stage_is_restored_if_database_still_references_it(self):
        self.create_file()
        quarantine = self.root / ".cammate-cleanup-quarantine"
        quarantine.mkdir()
        self.path.rename(quarantine / f"{uuid4().hex}--{self.name}")
        result = await self.service.run(ACTIVATION, CUTOFF, dry_run=False)
        self.assertFalse(self.path.exists())
        self.assertEqual(result.files, 1)
        self.assertIn("restored", [record["action"] for record in result.audit])

    async def test_retention_calls_snapshot_cleanup_before_history(self):
        self.create_file()

        class History:
            async def apply_retention(inner, cutoffs, dry_run):
                self.assertFalse(self.path.exists())
                return RetentionResult(dry_run, {"events": 0})

        retention = RetentionService(History(), ACTIVATION, 7, 7, 30, 365, face_retention_days=7,
                                     snapshot_cleanup=self.service)
        result = await retention.run(NOW, dry_run=False)
        self.assertEqual(result.affected_rows["snapshot_files"], 1)

    async def test_retention_preserves_snapshot_while_event_is_retained(self):
        self.create_file()

        class History:
            async def apply_retention(inner, cutoffs, dry_run):
                return RetentionResult(dry_run, {"events": 0})

        retention = RetentionService(History(), ACTIVATION, 20, 7, 30, 365, face_retention_days=7,
                                     snapshot_cleanup=self.service)
        result = await retention.run(NOW, dry_run=False)
        self.assertEqual(result.affected_rows["snapshot_files"], 0)
        self.assertTrue(self.path.exists())


if __name__ == "__main__":
    unittest.main()
