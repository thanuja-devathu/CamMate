ALTER TABLE summaries
    ADD COLUMN IF NOT EXISTS facts_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    ADD COLUMN IF NOT EXISTS source_references_json JSONB NOT NULL DEFAULT '[]'::jsonb;

ALTER TABLE summaries
    ADD CONSTRAINT summaries_facts_object
        CHECK (jsonb_typeof(facts_json) = 'object'),
    ADD CONSTRAINT summaries_source_references_array
        CHECK (jsonb_typeof(source_references_json) = 'array');

ALTER TABLE events
    DROP CONSTRAINT events_camera_session_pair,
    DROP CONSTRAINT events_legacy_scope,
    ADD CONSTRAINT events_camera_session_pair
        CHECK (
            event_type IN ('SUMMARY_GENERATED', 'SCENE_SUMMARIZED')
            OR (camera_id IS NULL) = (session_id IS NULL)
        ),
    ADD CONSTRAINT events_legacy_scope
        CHECK (
            is_legacy
            OR (camera_id IS NOT NULL AND session_id IS NOT NULL)
            OR event_type IN ('SUMMARY_GENERATED', 'SCENE_SUMMARIZED')
        );
