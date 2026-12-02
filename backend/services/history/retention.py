"""History retention policy and cutoff calculation."""

from datetime import datetime, timedelta, timezone

from repositories.interfaces import RetentionRepository, RetentionResult, RetentionCutoffs
from services.tracking.models import utc_timestamp
from services.history.snapshot_cleanup import SnapshotCleanupService


class RetentionService:
    def __init__(
        self,
        repository: RetentionRepository,
        activation_time: datetime,
        event_retention_days: int,
        snapshot_retention_days: int,
        track_retention_days: int,
        summary_retention_days: int,
        face_retention_days: int = 30,
        snapshot_cleanup: SnapshotCleanupService | None = None,
    ):
        self._repository = repository
        self._activation_time = utc_timestamp(activation_time, "activation_time")
        for field_name, value in (
            ("event_retention_days", event_retention_days),
            ("snapshot_retention_days", snapshot_retention_days),
            ("track_retention_days", track_retention_days),
            ("summary_retention_days", summary_retention_days),
            ("face_retention_days", face_retention_days),
        ):
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{field_name} must be a positive integer")
        self._event_retention_days = event_retention_days
        self._snapshot_retention_days = snapshot_retention_days
        self._track_retention_days = track_retention_days
        self._summary_retention_days = summary_retention_days
        self._face_retention_days = face_retention_days
        self._snapshot_cleanup = snapshot_cleanup

    async def run(
        self,
        now: datetime | None = None,
        *,
        dry_run: bool = True,
    ) -> RetentionResult:
        reference_time = utc_timestamp(now or datetime.now(timezone.utc), "now")
        cutoffs = RetentionCutoffs(
                activation_time=self._activation_time,
                event_cutoff=reference_time - timedelta(days=self._event_retention_days),
                snapshot_cutoff=reference_time - timedelta(days=self._snapshot_retention_days),
                track_cutoff=reference_time - timedelta(days=self._track_retention_days),
                summary_cutoff=reference_time - timedelta(days=self._summary_retention_days),
                face_cutoff=reference_time - timedelta(days=self._face_retention_days),
        )
        snapshot_result = None
        if self._snapshot_cleanup is not None:
            snapshot_result = await self._snapshot_cleanup.run(
                cutoffs.activation_time, min(cutoffs.snapshot_cutoff, cutoffs.event_cutoff, cutoffs.face_cutoff),
                dry_run=dry_run,
            )
        result = await self._repository.apply_retention(cutoffs, dry_run)
        if snapshot_result is None:
            return result
        return RetentionResult(dry_run=result.dry_run, affected_rows={
            **result.affected_rows,
            "snapshot_files": snapshot_result.files,
            "snapshot_references": snapshot_result.references,
            "snapshot_missing": snapshot_result.missing,
            "snapshot_orphans": snapshot_result.orphans,
        })
