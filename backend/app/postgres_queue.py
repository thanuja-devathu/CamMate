"""PostgreSQL storage for sampled frames and their independent analysis components."""

import json
import time
from contextlib import contextmanager

from psycopg.rows import dict_row

from core.database import PostgresDatabase


class FrameQueueError(RuntimeError):
    """A frame job could not be updated in its expected state."""


class PostgresFrameQueue:
    def __init__(self, database: PostgresDatabase):
        self.database = database

    def recover_interrupted(self):
        with self.database.connection(require_monitoring_lease=True) as connection:
            with connection.cursor() as cursor:
                cursor.execute("UPDATE monitoring.frame_analysis_jobs SET state='pending' WHERE state='processing'")
                cursor.execute("UPDATE monitoring.frame_components SET state='pending' WHERE state='processing'")

    @contextmanager
    def _cursor(self):
        with self.database.connection() as connection:
            with connection.cursor(row_factory=dict_row) as cursor:
                yield cursor

    def enqueue_frame_analysis(self, source_generation, captured_at, position, kind, label, frame_jpeg, *,
                               source_key=None, metadata=None):
        if source_generation < 0 or not frame_jpeg:
            raise ValueError("Frame queue requires a source generation and encoded image.")
        with self._cursor() as cursor:
            cursor.execute(
                "INSERT INTO monitoring.frame_analysis_jobs "
                "(source_generation,captured_at,position,kind,label,frame_jpeg,state,created_at) "
                "VALUES (%s,%s,%s,%s,%s,%s,'pending',%s) RETURNING id",
                (source_generation, captured_at, position, kind, label, frame_jpeg, time.time()),
            )
            job_id = cursor.fetchone()["id"]
            if source_key is not None:
                cursor.execute(
                    "INSERT INTO monitoring.frame_batches(job_id,source_key,rules,signature,metadata) "
                    "VALUES (%s,%s,'[]','',%s)",
                    (job_id, source_key, json.dumps(metadata or {}, allow_nan=False)),
                )
            return job_id

    def prepare_frame_batch(self, job_id, rules, signature, required):
        with self._cursor() as cursor:
            cursor.execute("SELECT state,source_generation FROM monitoring.frame_analysis_jobs WHERE id=%s FOR UPDATE",
                           (job_id,))
            job = cursor.fetchone()
            if job is None or job["state"] == "completed":
                return
            cursor.execute("SELECT signature FROM monitoring.frame_batches WHERE job_id=%s", (job_id,))
            batch = cursor.fetchone()
            cursor.execute("SELECT component FROM monitoring.frame_components WHERE job_id=%s", (job_id,))
            components = {row["component"] for row in cursor.fetchall()}
            if batch is not None and batch["signature"] == signature and components == required and job["state"] == "processing":
                return
            if batch is None:
                cursor.execute(
                    "INSERT INTO monitoring.frame_batches(job_id,source_key,rules,signature) VALUES (%s,%s,%s,%s)",
                    (job_id, f"legacy:{job['source_generation']}", json.dumps(rules), signature),
                )
            elif batch["signature"] != signature:
                cursor.execute("UPDATE monitoring.frame_batches SET rules=%s,signature=%s WHERE job_id=%s",
                               (json.dumps(rules), signature, job_id))
                cursor.execute("DELETE FROM monitoring.frame_components WHERE job_id=%s AND component!='yolo'",
                               (job_id,))
            cursor.execute("UPDATE monitoring.frame_analysis_jobs SET state='processing' WHERE id=%s", (job_id,))
            for component in ("yolo", "face", "ollama"):
                if component not in required:
                    cursor.execute("DELETE FROM monitoring.frame_components WHERE job_id=%s AND component=%s",
                                   (job_id, component))
                else:
                    cursor.execute(
                        "INSERT INTO monitoring.frame_components(job_id,component,state,signature) "
                        "VALUES (%s,%s,'pending',%s) ON CONFLICT (job_id,component) DO NOTHING",
                        (job_id, component, "independent" if component == "yolo" else signature),
                    )

    def unfinished_frame_jobs(self, limit=32):
        with self._cursor() as cursor:
            cursor.execute(
                "SELECT j.*,b.source_key,b.rules,b.signature,b.metadata FROM monitoring.frame_analysis_jobs j "
                "LEFT JOIN monitoring.frame_batches b ON b.job_id=j.id "
                "WHERE j.state!='completed' ORDER BY j.id LIMIT %s", (limit,),
            )
            return cursor.fetchall()

    def frames_needing_dispatch(self, signature, required, limit=32):
        mask = sum({"yolo": 1, "face": 2, "ollama": 4}[name] for name in required)
        with self._cursor() as cursor:
            cursor.execute(
                "SELECT j.id FROM monitoring.frame_analysis_jobs j "
                "LEFT JOIN monitoring.frame_batches b ON b.job_id=j.id "
                "WHERE j.state!='completed' AND (j.state='pending' OR b.signature IS NULL OR b.signature!=%s "
                "OR COALESCE((SELECT SUM(CASE component WHEN 'yolo' THEN 1 WHEN 'face' THEN 2 ELSE 4 END) "
                "FROM monitoring.frame_components WHERE job_id=j.id),0)!=%s) ORDER BY j.id LIMIT %s",
                (signature, mask, limit),
            )
            return [row["id"] for row in cursor.fetchall()]

    def claim_frame_component(self, component):
        with self._cursor() as cursor:
            cursor.execute(
                "WITH next_job AS (SELECT c.job_id,c.component FROM monitoring.frame_components c "
                "JOIN monitoring.frame_analysis_jobs j ON j.id=c.job_id "
                "WHERE c.component=%s AND c.state='pending' AND c.retry_at<=%s AND j.state='processing' "
                "ORDER BY c.job_id LIMIT 1 FOR UPDATE OF c SKIP LOCKED) "
                "UPDATE monitoring.frame_components c SET state='processing',attempts=c.attempts+1 "
                "FROM next_job n,monitoring.frame_analysis_jobs j,monitoring.frame_batches b "
                "WHERE c.job_id=n.job_id AND c.component=n.component AND j.id=c.job_id AND b.job_id=c.job_id "
                "RETURNING j.*,b.source_key,b.rules,b.metadata,c.signature AS component_signature,"
                "c.attempts AS component_attempts",
                (component, time.time()),
            )
            return cursor.fetchone()

    def finish_frame_component(self, job, component, result, error=None):
        retry_at = time.time() + min(60, 2 ** min(job["component_attempts"] - 1, 6)) if error else 0
        with self._cursor() as cursor:
            cursor.execute(
                "UPDATE monitoring.frame_components SET state=%s,result=%s,last_error=%s,retry_at=%s "
                "WHERE job_id=%s AND component=%s AND state='processing' AND signature=%s AND attempts=%s",
                ("pending" if error else "completed", json.dumps(result, allow_nan=False) if result is not None else None,
                 error, retry_at, job["id"], component, job["component_signature"], job["component_attempts"]),
            )
            return cursor.rowcount == 1

    def frame_component_results(self, job_id):
        with self._cursor() as cursor:
            cursor.execute("SELECT * FROM monitoring.frame_components WHERE job_id=%s", (job_id,))
            return {row["component"]: {"state": row["state"], "attempts": row["attempts"],
                                       "error": row["last_error"],
                                       "result": json.loads(row["result"]) if row["result"] else None}
                    for row in cursor.fetchall()}

    def load_frame_rule_state(self, source_key, rule_id, signature):
        with self._cursor() as cursor:
            cursor.execute("SELECT last_job_id,state FROM monitoring.frame_rule_states "
                           "WHERE source_key=%s AND rule_id=%s AND signature=%s",
                           (source_key, rule_id, signature))
            row = cursor.fetchone()
            return (row["last_job_id"], json.loads(row["state"])) if row else (0, {})

    def save_frame_rule_state(self, source_key, rule_id, signature, job_id, state):
        with self._cursor() as cursor:
            cursor.execute(
                "INSERT INTO monitoring.frame_rule_states(source_key,rule_id,signature,last_job_id,state) "
                "VALUES (%s,%s,%s,%s,%s) ON CONFLICT(source_key,rule_id) DO UPDATE SET "
                "signature=excluded.signature,last_job_id=excluded.last_job_id,state=excluded.state",
                (source_key, rule_id, signature, job_id, json.dumps(state, allow_nan=False)),
            )

    def complete_frame_analysis(self, job_id, result):
        with self._cursor() as cursor:
            cursor.execute(
                "UPDATE monitoring.frame_analysis_jobs SET state='completed',frame_jpeg=NULL,result=%s,"
                "last_error=NULL,completed_at=%s WHERE id=%s AND state='processing'",
                (json.dumps(result, separators=(",", ":"), allow_nan=False), time.time(), job_id),
            )
            if cursor.rowcount != 1:
                raise FrameQueueError(f"Frame-analysis job {job_id} is not in processing state.")
            cursor.execute("DELETE FROM monitoring.frame_components WHERE job_id=%s", (job_id,))

    def frame_analysis_queue_status(self):
        with self._cursor() as cursor:
            cursor.execute(
                "SELECT COUNT(*) FILTER (WHERE state='pending') AS pending,"
                "COUNT(*) FILTER (WHERE state='processing') AS processing,"
                "COUNT(*) FILTER (WHERE state='completed') AS completed,"
                "COALESCE(SUM(octet_length(frame_jpeg)),0) AS pending_bytes,"
                "MIN(created_at) FILTER (WHERE state='pending') AS oldest_pending_at,"
                "MAX(completed_at) AS last_completed_at,"
                "(SELECT last_error FROM monitoring.frame_analysis_jobs WHERE state='pending' "
                "AND last_error IS NOT NULL ORDER BY id LIMIT 1) AS last_error "
                "FROM monitoring.frame_analysis_jobs"
            )
            status = cursor.fetchone()
            cursor.execute("SELECT last_error FROM monitoring.frame_components WHERE last_error IS NOT NULL "
                           "AND state!='completed' ORDER BY job_id LIMIT 1")
            component_error = cursor.fetchone()
            status["last_error"] = status["last_error"] or (component_error["last_error"] if component_error else None)
            return status

    def recent_frame_analyses(self, since, limit=3600, source_generation=None):
        if limit < 1:
            raise ValueError("Frame-analysis query limit must be positive.")
        with self._cursor() as cursor:
            cursor.execute(
                "SELECT id,source_generation,captured_at,position,kind,label,result,last_error "
                "FROM monitoring.frame_analysis_jobs WHERE state='completed' AND captured_at >= %s "
                "AND (%s::bigint IS NULL OR source_generation=%s) ORDER BY captured_at,id LIMIT %s",
                (since, source_generation, source_generation, limit),
            )
            rows = cursor.fetchall()
            for row in rows:
                row["result"] = json.loads(row["result"]) if row["result"] else None
            return rows

    def prune_frame_analyses(self, before):
        with self._cursor() as cursor:
            for table in ("frame_components", "frame_batches"):
                cursor.execute(
                    f"DELETE FROM monitoring.{table} WHERE job_id IN "
                    "(SELECT id FROM monitoring.frame_analysis_jobs WHERE state='completed' AND captured_at<%s)",
                    (before,),
                )
            cursor.execute("DELETE FROM monitoring.frame_analysis_jobs WHERE state='completed' AND captured_at<%s",
                           (before,))
            deleted = cursor.rowcount
            cursor.execute("DELETE FROM monitoring.frame_rule_states WHERE source_key NOT IN "
                           "(SELECT source_key FROM monitoring.frame_batches)")
            return deleted

    def save_frame_context(self, source_generation, context, start_at, end_at, frames_included):
        if not context.strip() or start_at > end_at or frames_included < 1:
            raise ValueError("Frame context summary must contain valid text and coverage.")
        with self._cursor() as cursor:
            cursor.execute(
                "INSERT INTO monitoring.frame_context_summaries "
                "(source_generation,context,start_at,end_at,frames_included,generated_at) "
                "VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT(source_generation) DO UPDATE SET "
                "context=excluded.context,start_at=excluded.start_at,end_at=excluded.end_at,"
                "frames_included=excluded.frames_included,generated_at=excluded.generated_at",
                (source_generation, context.strip(), start_at, end_at, frames_included, time.time()),
            )

    def get_frame_context(self, source_generation):
        with self._cursor() as cursor:
            cursor.execute(
                "SELECT source_generation,context,start_at,end_at,frames_included,generated_at "
                "FROM monitoring.frame_context_summaries WHERE source_generation=%s", (source_generation,),
            )
            return cursor.fetchone()
