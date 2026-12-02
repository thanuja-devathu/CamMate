CREATE TABLE analysis_status (
    analysis_status_id UUID PRIMARY KEY,
    camera_id UUID NOT NULL,
    session_id UUID NOT NULL,
    component TEXT NOT NULL CHECK (component IN (
        'person_detection', 'tracking', 'face_analysis', 'weapon_analysis', 'summary_generation'
    )),
    status TEXT NOT NULL CHECK (status IN (
        'COMPLETED_POSITIVE', 'COMPLETED_NEGATIVE', 'SKIPPED', 'MODEL_UNAVAILABLE',
        'TIMEOUT', 'INVALID_RESPONSE', 'QUALITY_REJECTED', 'PARTIAL_COVERAGE', 'FAILED'
    )),
    started_at TIMESTAMPTZ NOT NULL,
    completed_at TIMESTAMPTZ NOT NULL,
    model_name TEXT,
    model_version TEXT,
    frames_attempted INTEGER NOT NULL CHECK (frames_attempted >= 0),
    frames_processed INTEGER NOT NULL CHECK (frames_processed BETWEEN 0 AND frames_attempted),
    reason TEXT,
    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb CHECK (jsonb_typeof(metadata_json) = 'object'),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT analysis_status_camera_session_fk FOREIGN KEY (camera_id, session_id)
        REFERENCES camera_sessions(camera_id, session_id),
    CONSTRAINT analysis_status_time_order CHECK (completed_at >= started_at)
);

CREATE INDEX analysis_status_camera_time_idx ON analysis_status (camera_id, started_at, completed_at);
CREATE INDEX analysis_status_session_component_idx ON analysis_status (camera_id, session_id, component);
