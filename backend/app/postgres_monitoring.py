"""PostgreSQL persistence for monitoring rules, alerts, and notification pairings."""

import json
import time

from .postgres_queue import PostgresFrameQueue

LINK_TTL = 15 * 60


def _record(row):
    if row is None:
        return None
    for key in ("actions", "results"):
        if key in row:
            row[key] = json.loads(row[key])
    if "enabled" in row:
        row["enabled"] = bool(row["enabled"])
    return row


class PostgresMonitoringStore(PostgresFrameQueue):
    def list_rules(self):
        with self._cursor() as cursor:
            cursor.execute("SELECT * FROM monitoring.rules ORDER BY id")
            return [_record(row) for row in cursor.fetchall()]

    def get_rule(self, rule_id):
        with self._cursor() as cursor:
            cursor.execute("SELECT * FROM monitoring.rules WHERE id=%s", (rule_id,))
            return _record(cursor.fetchone())

    def add_rule(self, name, instruction, actions, ref_image, cooldown, telegram_chat_id=None,
                 notify_name=None, ntfy_topic=None, ref_kind=None):
        with self._cursor() as cursor:
            cursor.execute(
                "INSERT INTO monitoring.rules(name,instruction,actions,ref_image,cooldown,created_at,"
                "telegram_chat_id,notify_name,ntfy_topic,ref_kind) "
                "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING *",
                (name, instruction, json.dumps(actions), ref_image, cooldown, time.time(), telegram_chat_id,
                 notify_name, ntfy_topic, ref_kind),
            )
            return _record(cursor.fetchone())

    def set_rule_enabled(self, rule_id, enabled):
        with self._cursor() as cursor:
            cursor.execute("UPDATE monitoring.rules SET enabled=%s WHERE id=%s", (int(enabled), rule_id))

    def update_rule(self, rule_id, name, instruction, actions, ref_image, cooldown, telegram_chat_id,
                    notify_name, ntfy_topic, ref_kind):
        with self._cursor() as cursor:
            cursor.execute(
                "UPDATE monitoring.rules SET name=%s,instruction=%s,actions=%s,ref_image=%s,cooldown=%s,"
                "telegram_chat_id=%s,notify_name=%s,ntfy_topic=%s,ref_kind=%s WHERE id=%s RETURNING *",
                (name, instruction, json.dumps(actions), ref_image, cooldown, telegram_chat_id, notify_name,
                 ntfy_topic, ref_kind, rule_id),
            )
            return _record(cursor.fetchone())

    def delete_rule(self, rule_id):
        with self._cursor() as cursor:
            cursor.execute("DELETE FROM monitoring.rules WHERE id=%s", (rule_id,))

    def add_event(self, rule_id, rule_name, message, snapshot, actions, extra=None):
        extra = extra or {}
        with self._cursor() as cursor:
            cursor.execute(
                "INSERT INTO monitoring.events(rule_id,rule_name,message,snapshot,actions,created_at,kind,score,"
                "ref_image,face_crop,review,frame_job_id,captured_at,alert_delay_seconds,source_frame_number,"
                "source_key,enhanced_crop) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id",
                (rule_id, rule_name, message, snapshot, json.dumps(actions), time.time(), extra.get("kind"),
                 extra.get("score"), extra.get("ref_image"), extra.get("face_crop"), extra.get("review"),
                 extra.get("frame_job_id"), extra.get("captured_at"), extra.get("alert_delay_seconds"),
                 extra.get("source_frame_number"), extra.get("source_key"), extra.get("enhanced_crop")),
            )
            return cursor.fetchone()["id"]

    def set_event_review(self, event_id, review):
        with self._cursor() as cursor:
            cursor.execute("UPDATE monitoring.events SET review=%s WHERE id=%s AND review IS NOT NULL",
                           (review, event_id))
            return cursor.rowcount == 1

    def set_event_results(self, event_id, results):
        with self._cursor() as cursor:
            cursor.execute("UPDATE monitoring.events SET results=%s WHERE id=%s", (json.dumps(results), event_id))

    def get_event(self, event_id):
        with self._cursor() as cursor:
            cursor.execute("SELECT * FROM monitoring.events WHERE id=%s", (event_id,))
            return _record(cursor.fetchone())

    def frame_event(self, job_id, rule_id):
        with self._cursor() as cursor:
            cursor.execute("SELECT * FROM monitoring.events WHERE frame_job_id=%s AND rule_id=%s",
                           (job_id, rule_id))
            return _record(cursor.fetchone())

    def latest_rule_event(self, rule_id, source_key):
        with self._cursor() as cursor:
            cursor.execute("SELECT * FROM monitoring.events WHERE rule_id=%s AND source_key=%s "
                           "ORDER BY id DESC LIMIT 1", (rule_id, source_key))
            return _record(cursor.fetchone())

    def list_events(self, limit=50):
        with self._cursor() as cursor:
            cursor.execute("SELECT * FROM monitoring.events ORDER BY id DESC LIMIT %s", (limit,))
            return [_record(row) for row in cursor.fetchall()]

    def clear_events(self):
        with self._cursor() as cursor:
            cursor.execute("DELETE FROM monitoring.events")

    def delete_event(self, event_id):
        with self._cursor() as cursor:
            cursor.execute("DELETE FROM monitoring.events WHERE id=%s", (event_id,))
            return cursor.rowcount == 1

    def event_stats(self):
        with self._cursor() as cursor:
            cursor.execute("SELECT COUNT(*) AS total,COUNT(*) FILTER (WHERE created_at >= %s) AS last24h "
                           "FROM monitoring.events", (time.time() - 86400,))
            return cursor.fetchone()

    def create_link(self, code):
        with self._cursor() as cursor:
            cursor.execute("DELETE FROM monitoring.telegram_links WHERE chat_id IS NULL AND created_at<%s",
                           (time.time() - LINK_TTL,))
            cursor.execute("INSERT INTO monitoring.telegram_links(code,created_at) VALUES (%s,%s)", (code, time.time()))

    def get_link(self, code):
        with self._cursor() as cursor:
            cursor.execute("SELECT * FROM monitoring.telegram_links WHERE code=%s "
                           "AND (chat_id IS NOT NULL OR created_at >= %s)", (code, time.time() - LINK_TTL))
            return cursor.fetchone()

    def pair_link(self, code, chat_id, name):
        with self._cursor() as cursor:
            cursor.execute("UPDATE monitoring.telegram_links SET chat_id=%s,name=%s WHERE code=%s "
                           "AND chat_id IS NULL AND created_at >= %s", (chat_id, name, code, time.time() - LINK_TTL))
            return cursor.rowcount == 1

    def delete_link(self, code):
        with self._cursor() as cursor:
            cursor.execute("UPDATE monitoring.rules SET enabled=0 WHERE telegram_chat_id IN "
                           "(SELECT chat_id FROM monitoring.telegram_links WHERE code=%s)", (code,))
            cursor.execute("DELETE FROM monitoring.telegram_links WHERE code=%s", (code,))

    def unlink_chat(self, chat_id):
        with self._cursor() as cursor:
            cursor.execute("DELETE FROM monitoring.telegram_links WHERE chat_id=%s", (chat_id,))
            cursor.execute("UPDATE monitoring.rules SET enabled=0 WHERE telegram_chat_id=%s", (chat_id,))
            return cursor.rowcount

    def create_ntfy_link(self, code, topic):
        with self._cursor() as cursor:
            cursor.execute("INSERT INTO monitoring.ntfy_links(code,topic,created_at) VALUES (%s,%s,%s)",
                           (code, topic, time.time()))

    def get_ntfy_link(self, code):
        with self._cursor() as cursor:
            cursor.execute("SELECT * FROM monitoring.ntfy_links WHERE code=%s", (code,))
            return cursor.fetchone()

    def delete_ntfy_link(self, code):
        with self._cursor() as cursor:
            cursor.execute("UPDATE monitoring.rules SET enabled=0 WHERE ntfy_topic IN "
                           "(SELECT topic FROM monitoring.ntfy_links WHERE code=%s)", (code,))
            cursor.execute("DELETE FROM monitoring.ntfy_links WHERE code=%s", (code,))
