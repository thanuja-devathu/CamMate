"""PostgreSQL enrollment and activation-bounded face history."""

import asyncio
from datetime import datetime
from uuid import UUID

import psycopg
from psycopg.types.json import Jsonb

from app.events import EventEnvelope, EventType
from core.database import PostgresDatabase, PostgresError
from repositories.interfaces import RepositoryError
from repositories.postgres_events import PostgresEventRepository
from services.faces.models import FaceHistoryItem, FaceMatchRecord, FaceProfile
from services.tracking.models import utc_timestamp


class FaceRepositoryError(RepositoryError):
    """Face enrollment or history persistence failed."""


class PostgresFaceRepository:
    def __init__(self, database: PostgresDatabase):
        self._database = database
        self._events = PostgresEventRepository(database)

    async def enroll_face(
        self,
        profile: FaceProfile,
        consented_by: str,
        consent_confirmed_at: datetime,
    ) -> None:
        consent_confirmed_at = utc_timestamp(consent_confirmed_at, "consent_confirmed_at")
        if (
            profile.created_at < self._database.activation_time
            or consent_confirmed_at < self._database.activation_time
        ):
            raise FaceRepositoryError("Face enrollment is before the configured activation time.")
        if len(profile.embedding) != 512 * 4:
            raise FaceRepositoryError("Face embedding must contain exactly 512 float32 values.")
        if not consented_by.strip():
            raise FaceRepositoryError("An authenticated enrollment actor is required.")
        try:
            await asyncio.to_thread(
                self._enroll_face,
                profile,
                consented_by,
                consent_confirmed_at,
            )
        except psycopg.Error as error:
            raise FaceRepositoryError(
                f"PostgreSQL face enrollment failed (SQLSTATE {error.sqlstate or 'unknown'})."
            ) from error
        except PostgresError as error:
            raise FaceRepositoryError("PostgreSQL face store is unavailable.") from error

    def _enroll_face(
        self,
        profile: FaceProfile,
        consented_by: str,
        consent_confirmed_at: datetime,
    ) -> None:
        with self._database.connection() as connection:
            with connection.transaction():
                connection.execute(
                    """
                    INSERT INTO faces (
                        face_id, camera_id, person_name, embedding, embedding_model,
                        model_version, reference_image, consented_by,
                        consent_confirmed_at, created_at
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, NULL, %s, %s, %s)
                    """,
                    (
                        profile.face_id,
                        profile.camera_id,
                        profile.person_name,
                        profile.embedding,
                        profile.embedding_model,
                        profile.model_version,
                        consented_by,
                        consent_confirmed_at,
                        profile.created_at,
                    ),
                )

    async def list_faces(self, camera_id: UUID | None = None) -> list[FaceProfile]:
        try:
            return await asyncio.to_thread(self._list_faces, camera_id)
        except psycopg.Error as error:
            raise FaceRepositoryError(
                f"PostgreSQL face query failed (SQLSTATE {error.sqlstate or 'unknown'})."
            ) from error
        except PostgresError as error:
            raise FaceRepositoryError("PostgreSQL face store is unavailable.") from error

    def _list_faces(self, camera_id: UUID | None) -> list[FaceProfile]:
        conditions = ["created_at >= %s"]
        params: list[object] = [self._database.activation_time]
        if camera_id is not None:
            conditions.append("(camera_id IS NULL OR camera_id = %s)")
            params.append(camera_id)
        statement = (
            "SELECT face_id, camera_id, person_name, embedding, embedding_model, model_version, created_at "
            f"FROM faces WHERE {' AND '.join(conditions)} "
            "ORDER BY person_name, created_at, face_id"
        )
        with self._database.connection() as connection:
            with connection.transaction():
                rows = connection.execute(statement, params).fetchall()
        return [_profile_from_row(row) for row in rows]

    async def list_embeddings(
        self,
        model_name: str,
        model_version: str,
        camera_id: UUID,
    ) -> list[FaceProfile]:
        try:
            return await asyncio.to_thread(
                self._list_embeddings,
                model_name,
                model_version,
                camera_id,
            )
        except psycopg.Error as error:
            raise FaceRepositoryError(
                f"PostgreSQL face embedding query failed (SQLSTATE {error.sqlstate or 'unknown'})."
            ) from error
        except PostgresError as error:
            raise FaceRepositoryError("PostgreSQL face store is unavailable.") from error

    def _list_embeddings(
        self,
        model_name: str,
        model_version: str,
        camera_id: UUID,
    ) -> list[FaceProfile]:
        with self._database.connection() as connection:
            with connection.transaction():
                rows = connection.execute(
                    """
                    SELECT face_id, camera_id, person_name, embedding, embedding_model, model_version, created_at
                      FROM faces
                     WHERE created_at >= %s
                       AND embedding_model = %s AND model_version = %s
                       AND (camera_id IS NULL OR camera_id = %s)
                     ORDER BY face_id
                    """,
                    (
                        self._database.activation_time,
                        model_name,
                        model_version,
                        camera_id,
                    ),
                ).fetchall()
        return [_profile_from_row(row) for row in rows]

    async def persist_match(self, match: FaceMatchRecord, event: EventEnvelope) -> bool:
        if (
            match.event_time < self._database.activation_time
            or match.created_at < self._database.activation_time
            or event.event_time < self._database.activation_time
            or event.created_at < self._database.activation_time
        ):
            raise FaceRepositoryError("Face match is before the configured activation time.")
        if (
            event.event_type is not EventType.FACE_MATCHED
            or event.event_id != match.match_id
            or event.camera_id != match.camera_id
            or event.session_id != match.session_id
            or event.event_time != match.event_time
        ):
            raise FaceRepositoryError("Face match and FACE_MATCHED event identities do not agree.")
        payload = event.model_extra or {}
        try:
            event_face_id = UUID(str(payload.get("face_id", "")))
        except ValueError:
            raise FaceRepositoryError("FACE_MATCHED event is missing a valid face_id.") from None
        if (
            event_face_id != match.face_id
            or event.confidence != match.confidence
            or payload.get("embedding_model") != match.embedding_model
            or payload.get("model_version") != match.model_version
            or payload.get("quality") != match.quality
        ):
            raise FaceRepositoryError("Face match and FACE_MATCHED event data do not agree.")
        try:
            return await asyncio.to_thread(self._persist_match, match, event)
        except psycopg.Error as error:
            raise FaceRepositoryError(
                f"PostgreSQL face-match write failed (SQLSTATE {error.sqlstate or 'unknown'})."
            ) from error
        except PostgresError as error:
            raise FaceRepositoryError("PostgreSQL face store is unavailable.") from error
        except RepositoryError as error:
            raise FaceRepositoryError(f"Face-match event persistence failed: {error}") from error

    def _persist_match(self, match: FaceMatchRecord, event: EventEnvelope) -> bool:
        with self._database.connection() as connection:
            with connection.transaction():
                self._events.persist_on_connection(connection, event)
                inserted = connection.execute(
                    """
                    INSERT INTO face_matches (
                        match_id, face_id, camera_id, session_id, event_time, created_at,
                        confidence, embedding_model, model_version, quality_json, snapshot_path
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, NULL)
                    ON CONFLICT (match_id, event_time) DO NOTHING
                    RETURNING match_id
                    """,
                    (
                        match.match_id,
                        match.face_id,
                        match.camera_id,
                        match.session_id,
                        match.event_time,
                        match.created_at,
                        match.confidence,
                        match.embedding_model,
                        match.model_version,
                        Jsonb(match.quality),
                    ),
                ).fetchone()
                if inserted is not None:
                    return True
                existing = connection.execute(
                    """
                    SELECT face_id, camera_id, session_id, created_at, confidence,
                           embedding_model, model_version, quality_json
                      FROM face_matches
                     WHERE match_id = %s AND event_time = %s
                    """,
                    (match.match_id, match.event_time),
                ).fetchone()
                expected = (
                    match.face_id,
                    match.camera_id,
                    match.session_id,
                    match.created_at,
                    match.confidence,
                    match.embedding_model,
                    match.model_version,
                    match.quality,
                )
                if existing != expected:
                    raise FaceRepositoryError("Face match ID was replayed with different match data.")
                return False

    async def query_history(
        self,
        camera_id: UUID | None = None,
        face_id: UUID | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[FaceHistoryItem]:
        if start_time is not None:
            start_time = utc_timestamp(start_time, "start_time")
        effective_start = max(start_time, self._database.activation_time) if start_time else self._database.activation_time
        if end_time is not None:
            end_time = utc_timestamp(end_time, "end_time")
        if limit < 1 or limit > 1000 or offset < 0:
            raise ValueError("Face history pagination is out of range.")
        if end_time is not None and effective_start > end_time:
            return []
        try:
            return await asyncio.to_thread(
                self._query_history,
                camera_id,
                face_id,
                effective_start,
                end_time,
                limit,
                offset,
            )
        except psycopg.Error as error:
            raise FaceRepositoryError(
                f"PostgreSQL face history query failed (SQLSTATE {error.sqlstate or 'unknown'})."
            ) from error
        except PostgresError as error:
            raise FaceRepositoryError("PostgreSQL face history store is unavailable.") from error

    def _query_history(
        self,
        camera_id: UUID | None,
        face_id: UUID | None,
        start_time: datetime,
        end_time: datetime | None,
        limit: int,
        offset: int,
    ) -> list[FaceHistoryItem]:
        conditions = ["m.event_time >= %s"]
        params: list[object] = [self._database.activation_time]
        if camera_id is not None:
            conditions.append("m.camera_id = %s")
            params.append(camera_id)
        if face_id is not None:
            conditions.append("m.face_id = %s")
            params.append(face_id)
        conditions.append("m.event_time >= %s")
        params.append(start_time)
        if end_time is not None:
            conditions.append("m.event_time <= %s")
            params.append(end_time)
        known_statement = (
            """
            SELECT m.match_id AS event_id, 'FACE_MATCHED'::text, m.camera_id, m.session_id,
                   m.event_time, m.created_at, m.face_id, f.person_name,
                   m.confidence, m.quality_json
              FROM face_matches AS m
              JOIN faces AS f ON f.face_id = m.face_id
             WHERE """
            + " AND ".join(conditions)
        )
        unknown_conditions = [
            "e.event_type = 'UNKNOWN_FACE'",
            "e.event_time >= %s",
        ]
        unknown_params: list[object] = [self._database.activation_time]
        if camera_id is not None:
            unknown_conditions.append("e.camera_id = %s")
            unknown_params.append(camera_id)
        if face_id is not None:
            unknown_conditions.append("FALSE")
        unknown_conditions.append("e.event_time >= %s")
        unknown_params.append(start_time)
        if end_time is not None:
            unknown_conditions.append("e.event_time <= %s")
            unknown_params.append(end_time)
        unknown_statement = (
            """
            SELECT e.event_id, 'UNKNOWN_FACE'::text, e.camera_id, e.session_id,
                   e.event_time, e.created_at, NULL::uuid, NULL::text, e.confidence,
                   COALESCE(e.metadata_json #> '{_storage_v1,payload,quality}', '{}'::jsonb)
              FROM events AS e
             WHERE """
            + " AND ".join(unknown_conditions)
        )
        statement = (
            f"SELECT * FROM ({known_statement} UNION ALL {unknown_statement}) AS face_history "
            "ORDER BY event_time DESC, event_id ASC LIMIT %s OFFSET %s"
        )
        params.extend(unknown_params)
        params.extend((limit, offset))
        with self._database.connection() as connection:
            with connection.transaction():
                rows = connection.execute(statement, params).fetchall()
        return [
            FaceHistoryItem(
                event_id=row[0],
                event_type=row[1],
                camera_id=row[2],
                session_id=row[3],
                event_time=row[4],
                created_at=row[5],
                face_id=row[6],
                person_name=row[7],
                confidence=row[8],
                quality=row[9] or {},
            )
            for row in rows
        ]

    async def delete_face(self, face_id: UUID) -> bool:
        try:
            return await asyncio.to_thread(self._delete_face, face_id)
        except psycopg.Error as error:
            raise FaceRepositoryError(
                f"PostgreSQL face deletion failed (SQLSTATE {error.sqlstate or 'unknown'})."
            ) from error
        except PostgresError as error:
            raise FaceRepositoryError("PostgreSQL face store is unavailable.") from error

    def _delete_face(self, face_id: UUID) -> bool:
        with self._database.connection() as connection:
            with connection.transaction():
                found = connection.execute(
                    "SELECT face_id FROM faces WHERE face_id = %s AND created_at >= %s",
                    (face_id, self._database.activation_time),
                ).fetchone()
                if found is None:
                    return False
                connection.execute(
                    """
                    UPDATE events
                       SET metadata_json = jsonb_set(
                               metadata_json,
                               '{_storage_v1,payload}',
                               (metadata_json #> '{_storage_v1,payload}')
                                   - 'face_id' - 'person_name' - 'match_score',
                               TRUE
                           ),
                           description = 'Face enrollment deleted; identity removed',
                           confidence = NULL
                     WHERE event_type = 'FACE_MATCHED'
                       AND event_time >= %s
                       AND metadata_json #>> '{_storage_v1,payload,face_id}' = %s
                    """,
                    (self._database.activation_time, str(face_id)),
                )
                connection.execute("DELETE FROM faces WHERE face_id = %s", (face_id,))
                return True


def _profile_from_row(row) -> FaceProfile:
    return FaceProfile(
        face_id=row[0],
        camera_id=row[1],
        person_name=row[2],
        embedding=bytes(row[3]),
        embedding_model=row[4],
        model_version=row[5],
        created_at=row[6],
    )
