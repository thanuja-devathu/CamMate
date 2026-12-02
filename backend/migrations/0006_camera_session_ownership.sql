ALTER TABLE camera_sessions
    ADD COLUMN application_instance_id UUID,
    ADD COLUMN deployment_id UUID,
    ADD COLUMN owner_boot_id UUID,
    ADD COLUMN owner_pid_namespace BIGINT,
    ADD COLUMN owner_pid INTEGER,
    ADD COLUMN owner_process_start BIGINT,
    ADD COLUMN heartbeat_at TIMESTAMPTZ,
    ADD COLUMN session_status TEXT NOT NULL DEFAULT 'ACTIVE',
    ADD COLUMN interruption_reason TEXT;

UPDATE camera_sessions SET session_status = 'CLOSED' WHERE ended_at IS NOT NULL;

ALTER TABLE camera_sessions
    ADD CONSTRAINT camera_session_status_valid CHECK (session_status IN ('ACTIVE', 'CLOSED', 'INTERRUPTED')),
    ADD CONSTRAINT camera_session_status_end CHECK (
        (session_status = 'ACTIVE' AND ended_at IS NULL)
        OR (session_status IN ('CLOSED', 'INTERRUPTED') AND ended_at IS NOT NULL)
    ),
    ADD CONSTRAINT camera_session_interruption_reason CHECK (
        (session_status = 'INTERRUPTED') = (interruption_reason IS NOT NULL)
    );
