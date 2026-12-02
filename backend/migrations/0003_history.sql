CREATE TABLE IF NOT EXISTS tracking_frame_registry (
    camera_id UUID NOT NULL,
    session_id UUID NOT NULL,
    source_frame_number BIGINT NOT NULL CHECK (source_frame_number > 0),
    event_time TIMESTAMPTZ NOT NULL,
    content_hash TEXT NOT NULL CHECK (length(content_hash) = 64),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (camera_id, session_id, source_frame_number),
    CONSTRAINT tracking_frame_registry_session_fk
        FOREIGN KEY (camera_id, session_id)
        REFERENCES camera_sessions(camera_id, session_id)
);

CREATE INDEX IF NOT EXISTS tracking_frame_registry_event_time_idx
    ON tracking_frame_registry (event_time DESC);

CREATE TABLE IF NOT EXISTS summaries (
    summary_id UUID PRIMARY KEY,
    camera_id UUID REFERENCES cameras(camera_id),
    period_type TEXT NOT NULL CHECK (period_type IN ('hourly', 'daily', 'weekly')),
    start_time TIMESTAMPTZ NOT NULL,
    end_time TIMESTAMPTZ NOT NULL,
    summary_text TEXT NOT NULL CHECK (length(btrim(summary_text)) > 0),
    generated_at TIMESTAMPTZ NOT NULL,
    CONSTRAINT summaries_window_order CHECK (end_time >= start_time),
    CONSTRAINT summaries_scope_period_unique
        UNIQUE NULLS NOT DISTINCT (camera_id, period_type, start_time, end_time)
);

CREATE INDEX IF NOT EXISTS summaries_period_window_idx
    ON summaries (period_type, start_time DESC, generated_at DESC);

CREATE INDEX IF NOT EXISTS summaries_camera_period_window_idx
    ON summaries (camera_id, period_type, start_time DESC, generated_at DESC);
