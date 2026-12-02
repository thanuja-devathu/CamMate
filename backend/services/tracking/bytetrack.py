"""Ultralytics ByteTrack adapter scoped to one camera and source session."""

import threading
from dataclasses import dataclass
from datetime import datetime
from types import SimpleNamespace
from typing import Iterable
from uuid import UUID

import numpy as np

from services.tracking.models import Detection, TrackIdentity, TrackedObject


class TrackingDependencyError(RuntimeError):
    """The configured ByteTrack implementation is unavailable."""


@dataclass(frozen=True)
class ByteTrackConfig:
    high_threshold: float = 0.25
    low_threshold: float = 0.10
    new_track_threshold: float = 0.25
    track_buffer: int = 30
    match_threshold: float = 0.80
    fuse_score: bool = True

    def __post_init__(self) -> None:
        if not 0 <= self.low_threshold < self.high_threshold <= 1:
            raise ValueError("ByteTrack thresholds must satisfy 0 <= low < high <= 1")
        if not 0 <= self.new_track_threshold <= 1:
            raise ValueError("new_track_threshold must be between 0 and 1")
        if not 0 <= self.match_threshold <= 1:
            raise ValueError("match_threshold must be between 0 and 1")
        if self.track_buffer < 1:
            raise ValueError("track_buffer must be positive")


class ByteTrackTracker:
    """Wraps Ultralytics BYTETracker and preserves identity within a camera session."""

    def __init__(
        self,
        camera_id: UUID,
        session_id: UUID,
        config: ByteTrackConfig | None = None,
    ):
        try:
            from ultralytics.engine.results import Boxes
            from ultralytics.trackers.byte_tracker import BYTETracker
        except ImportError as error:
            raise TrackingDependencyError(
                "ByteTrack requires the installed Ultralytics tracker dependencies."
            ) from error

        self.camera_id = camera_id
        self.session_id = session_id
        self._boxes_type = Boxes
        self._config = config or ByteTrackConfig()
        self._tracker = BYTETracker(
            SimpleNamespace(
                track_high_thresh=self._config.high_threshold,
                track_low_thresh=self._config.low_threshold,
                new_track_thresh=self._config.new_track_threshold,
                track_buffer=self._config.track_buffer,
                match_thresh=self._config.match_threshold,
                fuse_score=self._config.fuse_score,
            )
        )
        self._reported_removed: set[int] = set()
        self._lock = threading.RLock()

    def update(
        self,
        detections: Iterable[Detection],
        frame: np.ndarray,
        captured_at: datetime,
    ) -> tuple[tuple[TrackedObject, ...], tuple[int, ...], int]:
        if frame.ndim < 2:
            raise ValueError("frame must have image dimensions")
        height, width = frame.shape[:2]
        if height < 1 or width < 1:
            raise ValueError("frame dimensions must be positive")
        people = tuple(detection for detection in detections if detection.label.casefold() == "person")
        boxes = np.asarray(
            [
                (*detection.box, detection.confidence, detection.class_id)
                for detection in people
            ],
            dtype=np.float32,
        ).reshape((-1, 6))
        tracker_input = self._boxes_type(boxes, (height, width))

        with self._lock:
            output = self._tracker.update(tracker_input, frame)
            frame_number = self._tracker.frame_id
            if output.size == 0:
                tracked: tuple[TrackedObject, ...] = ()
            else:
                tracked_items = []
                for row in output:
                    x1, y1, x2, y2, track_id, confidence, class_id, detection_index = row[:8]
                    detection = people[int(detection_index)]
                    tracked_items.append(
                        TrackedObject(
                            identity=TrackIdentity(self.camera_id, self.session_id, int(track_id)),
                            label=detection.label,
                            confidence=float(confidence),
                            box=(float(x1), float(y1), float(x2), float(y2)),
                            frame_number=frame_number,
                            captured_at=captured_at,
                        )
                    )
                tracked = tuple(tracked_items)

            newly_removed = []
            for item in self._tracker.removed_stracks:
                track_id = int(item.track_id)
                if track_id not in self._reported_removed:
                    newly_removed.append(track_id)
                    self._reported_removed.add(track_id)
            return tracked, tuple(newly_removed), frame_number

    def reset(self) -> None:
        with self._lock:
            self._tracker.reset()
            self._reported_removed.clear()
