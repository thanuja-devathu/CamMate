CREATE TABLE zones (
    camera_id UUID NOT NULL REFERENCES cameras(camera_id),
    zone_id UUID NOT NULL,
    name TEXT NOT NULL,
    polygon_json JSONB NOT NULL CHECK (jsonb_typeof(polygon_json) = 'array'),
    initial_occupancy INTEGER NOT NULL DEFAULT 0 CHECK (initial_occupancy >= 0),
    loitering_seconds DOUBLE PRECISION CHECK (loitering_seconds IS NULL OR loitering_seconds > 0),
    crowd_threshold INTEGER CHECK (crowd_threshold IS NULL OR crowd_threshold > 0),
    restricted BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (camera_id, zone_id)
);

CREATE INDEX zones_camera_name_idx ON zones (camera_id, name);

CREATE UNIQUE INDEX camera_sessions_one_active_camera_idx
    ON camera_sessions (camera_id)
    WHERE ended_at IS NULL;

CREATE TABLE crossing_lines (
    camera_id UUID NOT NULL,
    line_id UUID NOT NULL,
    name TEXT NOT NULL,
    zone_id UUID,
    start_point JSONB NOT NULL CHECK (
        jsonb_typeof(start_point) = 'array' AND jsonb_array_length(start_point) = 2
    ),
    end_point JSONB NOT NULL CHECK (
        jsonb_typeof(end_point) = 'array' AND jsonb_array_length(end_point) = 2
    ),
    enter_direction TEXT NOT NULL CHECK (
        enter_direction IN ('negative_to_positive', 'positive_to_negative')
    ),
    event_kind TEXT CHECK (event_kind IN ('PERSON_ENTERED', 'PERSON_EXITED')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (camera_id, line_id),
    CONSTRAINT crossing_lines_zone_fk FOREIGN KEY (camera_id, zone_id)
        REFERENCES zones(camera_id, zone_id)
);

CREATE INDEX crossing_lines_zone_idx ON crossing_lines (camera_id, zone_id);

ALTER TABLE occupancy
    ADD COLUMN zone_id UUID,
    ADD CONSTRAINT occupancy_zone_fk FOREIGN KEY (camera_id, zone_id)
        REFERENCES zones(camera_id, zone_id);
