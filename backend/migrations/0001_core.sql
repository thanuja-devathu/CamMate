CREATE TABLE IF NOT EXISTS cameras (
    camera_id UUID PRIMARY KEY,
    name TEXT NOT NULL,
    source TEXT NOT NULL,
    camera_type TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS camera_sessions (
    session_id UUID PRIMARY KEY,
    camera_id UUID NOT NULL REFERENCES cameras(camera_id),
    started_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    ended_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT camera_sessions_camera_session_unique UNIQUE (camera_id, session_id),
    CONSTRAINT camera_sessions_time_order CHECK (ended_at IS NULL OR ended_at >= started_at)
);

CREATE TABLE IF NOT EXISTS event_id_registry (
    event_id UUID PRIMARY KEY,
    event_time TIMESTAMPTZ NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT event_id_registry_composite_unique UNIQUE (event_id, event_time)
);

CREATE TABLE IF NOT EXISTS events (
    event_id UUID NOT NULL,
    event_time TIMESTAMPTZ NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    camera_id UUID,
    session_id UUID,
    event_type TEXT NOT NULL,
    confidence DOUBLE PRECISION CHECK (confidence IS NULL OR confidence BETWEEN 0 AND 1),
    description TEXT,
    snapshot_path TEXT,
    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    is_legacy BOOLEAN NOT NULL DEFAULT FALSE,
    PRIMARY KEY (event_id, event_time),
    CONSTRAINT events_registry_fk FOREIGN KEY (event_id, event_time)
        REFERENCES event_id_registry(event_id, event_time),
    CONSTRAINT events_camera_session_fk FOREIGN KEY (camera_id, session_id)
        REFERENCES camera_sessions(camera_id, session_id),
    CONSTRAINT events_camera_session_pair CHECK ((camera_id IS NULL) = (session_id IS NULL)),
    CONSTRAINT events_legacy_scope CHECK (is_legacy OR (camera_id IS NOT NULL AND session_id IS NOT NULL))
) PARTITION BY RANGE (event_time);

CREATE INDEX IF NOT EXISTS events_camera_time_idx ON events (camera_id, event_time DESC);
CREATE INDEX IF NOT EXISTS events_type_time_idx ON events (event_type, event_time DESC);
CREATE INDEX IF NOT EXISTS events_created_at_idx ON events (created_at DESC);

CREATE TABLE IF NOT EXISTS tracks (
    camera_id UUID NOT NULL,
    session_id UUID NOT NULL,
    track_id BIGINT NOT NULL,
    started_at TIMESTAMPTZ NOT NULL,
    ended_at TIMESTAMPTZ,
    last_seen TIMESTAMPTZ NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (camera_id, session_id, track_id),
    CONSTRAINT tracks_camera_session_fk FOREIGN KEY (camera_id, session_id)
        REFERENCES camera_sessions(camera_id, session_id),
    CONSTRAINT tracks_time_order CHECK (ended_at IS NULL OR ended_at >= started_at),
    CONSTRAINT tracks_last_seen_after_start CHECK (last_seen >= started_at)
);

CREATE INDEX IF NOT EXISTS tracks_session_last_seen_idx
    ON tracks (camera_id, session_id, last_seen DESC);

CREATE TABLE IF NOT EXISTS occupancy (
    occupancy_id UUID NOT NULL,
    event_time TIMESTAMPTZ NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    camera_id UUID NOT NULL,
    session_id UUID NOT NULL,
    occupancy_count INTEGER NOT NULL CHECK (occupancy_count >= 0),
    entries_count INTEGER NOT NULL DEFAULT 0 CHECK (entries_count >= 0),
    exits_count INTEGER NOT NULL DEFAULT 0 CHECK (exits_count >= 0),
    PRIMARY KEY (occupancy_id, event_time),
    CONSTRAINT occupancy_camera_session_fk FOREIGN KEY (camera_id, session_id)
        REFERENCES camera_sessions(camera_id, session_id)
) PARTITION BY RANGE (event_time);

CREATE INDEX IF NOT EXISTS occupancy_camera_time_idx ON occupancy (camera_id, event_time DESC);

CREATE TABLE IF NOT EXISTS alert_id_registry (
    alert_id UUID PRIMARY KEY,
    event_time TIMESTAMPTZ NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT alert_id_registry_composite_unique UNIQUE (alert_id, event_time)
);

CREATE TABLE IF NOT EXISTS alerts (
    alert_id UUID NOT NULL,
    event_time TIMESTAMPTZ NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    resolved_at TIMESTAMPTZ,
    rule_id UUID,
    event_id UUID NOT NULL,
    event_event_time TIMESTAMPTZ NOT NULL,
    status TEXT NOT NULL,
    severity TEXT,
    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    PRIMARY KEY (alert_id, event_time),
    CONSTRAINT alerts_registry_fk FOREIGN KEY (alert_id, event_time)
        REFERENCES alert_id_registry(alert_id, event_time),
    CONSTRAINT alerts_event_fk FOREIGN KEY (event_id, event_event_time)
        REFERENCES events(event_id, event_time),
    CONSTRAINT alerts_resolved_time_order CHECK (resolved_at IS NULL OR resolved_at >= created_at)
) PARTITION BY RANGE (event_time);

CREATE INDEX IF NOT EXISTS alerts_status_time_idx ON alerts (status, event_time DESC);
CREATE INDEX IF NOT EXISTS alerts_event_time_idx ON alerts (event_id, event_event_time);

CREATE OR REPLACE FUNCTION ensure_month_partition(parent_table regclass, target_time TIMESTAMPTZ)
RETURNS VOID
LANGUAGE plpgsql
AS $$
DECLARE
    parent_schema TEXT;
    parent_name TEXT;
    month_start TIMESTAMPTZ;
    month_end TIMESTAMPTZ;
    partition_name TEXT;
BEGIN
    SELECT namespace.nspname, relation.relname
      INTO parent_schema, parent_name
      FROM pg_class AS relation
      JOIN pg_namespace AS namespace ON namespace.oid = relation.relnamespace
     WHERE relation.oid = parent_table;

    IF parent_schema <> 'public' OR parent_name NOT IN ('events', 'occupancy', 'alerts') THEN
        RAISE EXCEPTION 'Unsupported partitioned table';
    END IF;
    IF target_time IS NULL THEN
        RAISE EXCEPTION 'Partition timestamp is required';
    END IF;

    month_start := date_trunc('month', target_time AT TIME ZONE 'UTC') AT TIME ZONE 'UTC';
    month_end := month_start + INTERVAL '1 month';
    partition_name := parent_name || '_' || to_char(month_start AT TIME ZONE 'UTC', 'YYYYMM');

    PERFORM pg_advisory_xact_lock(hashtextextended(parent_schema || '.' || partition_name, 0));
    EXECUTE format(
        'CREATE TABLE IF NOT EXISTS %I.%I PARTITION OF %I.%I FOR VALUES FROM (%L) TO (%L)',
        parent_schema,
        partition_name,
        parent_schema,
        parent_name,
        month_start,
        month_end
    );
END;
$$;
