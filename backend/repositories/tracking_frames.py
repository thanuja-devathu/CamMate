"""Canonical content identity for idempotent live tracking-frame writes."""

import hashlib
import json

from repositories.interfaces import TrackingFrameWrite


def tracking_frame_fingerprint(frame: TrackingFrameWrite) -> str:
    event_payloads = []
    for event in frame.events:
        payload = event.model_dump(mode="json")
        payload.pop("event_id", None)
        payload.pop("created_at", None)
        event_payloads.append(payload)

    content = {
        "camera_id": str(frame.camera_id),
        "session_id": str(frame.session_id),
        "source_frame_number": frame.source_frame_number,
        "event_time": frame.event_time.isoformat(),
        "tracks": [
            {
                "track_id": track.identity.track_id,
                "started_at": track.started_at.isoformat(),
                "last_seen": track.last_seen.isoformat(),
                "ended_at": track.ended_at.isoformat() if track.ended_at is not None else None,
            }
            for track in sorted(frame.tracks, key=lambda item: item.identity.track_id)
        ],
        "ended_track_ids": sorted(frame.ended_track_ids),
        "occupancy": [
            {
                "zone_id": str(snapshot.zone_id),
                "event_time": snapshot.event_time.isoformat(),
                "occupancy_count": snapshot.occupancy_count,
                "entries_count": snapshot.entries_count,
                "exits_count": snapshot.exits_count,
            }
            for snapshot in sorted(frame.occupancy_snapshots, key=lambda item: str(item.zone_id))
        ],
        "events": sorted(
            event_payloads,
            key=lambda item: (
                item["event_type"],
                item["event_time"],
                str(item.get("track_id", "")),
                str(item.get("zone_id", "")),
                str(item.get("line_id", "")),
            ),
        ),
    }
    encoded = json.dumps(content, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
