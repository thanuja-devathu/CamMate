CREATE TABLE faces (
    face_id UUID PRIMARY KEY,
    camera_id UUID REFERENCES cameras(camera_id),
    person_name TEXT NOT NULL CHECK (length(btrim(person_name)) BETWEEN 1 AND 160),
    embedding BYTEA NOT NULL CHECK (octet_length(embedding) = 2048),
    embedding_model TEXT NOT NULL,
    model_version TEXT NOT NULL,
    reference_image TEXT,
    consented_by TEXT NOT NULL CHECK (length(btrim(consented_by)) > 0),
    consent_confirmed_at TIMESTAMPTZ NOT NULL,
    created_at TIMESTAMPTZ NOT NULL,
    CONSTRAINT faces_activation_order CHECK (created_at >= consent_confirmed_at)
);

CREATE INDEX faces_camera_name_idx ON faces (camera_id, person_name);
CREATE INDEX faces_model_version_idx ON faces (embedding_model, model_version, created_at DESC);

CREATE TABLE face_matches (
    match_id UUID NOT NULL,
    face_id UUID NOT NULL REFERENCES faces(face_id) ON DELETE CASCADE,
    camera_id UUID NOT NULL,
    session_id UUID NOT NULL,
    event_time TIMESTAMPTZ NOT NULL,
    created_at TIMESTAMPTZ NOT NULL,
    confidence DOUBLE PRECISION NOT NULL CHECK (confidence BETWEEN 0 AND 1),
    embedding_model TEXT NOT NULL,
    model_version TEXT NOT NULL,
    quality_json JSONB NOT NULL CHECK (jsonb_typeof(quality_json) = 'object'),
    snapshot_path TEXT,
    PRIMARY KEY (match_id, event_time),
    CONSTRAINT face_matches_camera_session_fk
        FOREIGN KEY (camera_id, session_id)
        REFERENCES camera_sessions(camera_id, session_id)
);

CREATE INDEX face_matches_face_time_idx ON face_matches (face_id, event_time DESC);
CREATE INDEX face_matches_camera_time_idx ON face_matches (camera_id, event_time DESC);
CREATE INDEX face_matches_session_time_idx ON face_matches (camera_id, session_id, event_time DESC);
