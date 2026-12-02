"""Process-wide access to CamMate's PostgreSQL monitoring store.

Call sites use `db.<operation>(...)`. The store is installed once at startup with `configure()`; until then every
operation fails with a clear DatabaseError rather than silently using another datastore.
"""
from .postgres_monitoring import PostgresMonitoringStore


class DatabaseError(RuntimeError):
    """The monitoring database is unavailable or not configured."""


_store: PostgresMonitoringStore | None = None


def configure(store: PostgresMonitoringStore | None) -> None:
    global _store
    _store = store


def current() -> PostgresMonitoringStore:
    if _store is None:
        raise DatabaseError("The monitoring database is not configured; the application did not finish starting.")
    return _store


def _operation(name: str):
    def call(*args, **kwargs):
        return getattr(current(), name)(*args, **kwargs)

    call.__name__ = name
    call.__doc__ = getattr(PostgresMonitoringStore, name).__doc__
    return call


OPERATIONS = (
    "add_event",
    "add_rule",
    "claim_frame_component",
    "clear_events",
    "complete_frame_analysis",
    "create_link",
    "create_ntfy_link",
    "delete_event",
    "delete_link",
    "delete_ntfy_link",
    "delete_rule",
    "enqueue_frame_analysis",
    "event_stats",
    "finish_frame_component",
    "frame_analysis_queue_status",
    "frame_component_results",
    "frame_event",
    "frames_needing_dispatch",
    "get_event",
    "get_frame_context",
    "get_link",
    "get_ntfy_link",
    "get_rule",
    "latest_rule_event",
    "list_events",
    "list_rules",
    "load_frame_rule_state",
    "pair_link",
    "prepare_frame_batch",
    "prune_frame_analyses",
    "recent_frame_analyses",
    "save_frame_context",
    "save_frame_rule_state",
    "set_event_results",
    "set_event_review",
    "set_rule_enabled",
    "unfinished_frame_jobs",
    "unlink_chat",
    "update_rule",
)
for _name in OPERATIONS:
    globals()[_name] = _operation(_name)
