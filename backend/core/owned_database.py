"""Provision and remove a dedicated PostgreSQL database owned by this installation."""

import fcntl
import json
import os
import re
import secrets
import tempfile
import uuid
from dataclasses import dataclass
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit, urlunsplit

import psycopg
from psycopg import sql

_NAME = re.compile(r"cammate_[0-9a-f]{32}\Z")
_TOKEN = re.compile(r"[0-9a-f]{64}\Z")
_COMMENT_PREFIX = "cammate-installation:"


class OwnedDatabaseError(RuntimeError):
    """The dedicated database cannot be created or its identity cannot be verified."""


@dataclass(frozen=True)
class DatabaseIdentity:
    name: str
    token: str
    oid: int | None = None


@contextmanager
def _lock_identity(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(path.name + ".lock")
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.is_symlink():
            raise OwnedDatabaseError("Database ownership record cannot be a symbolic link.")
        yield


def _read_identity(path: Path) -> DatabaseIdentity:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        name, token, oid = record["name"], record["token"], record.get("oid")
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise OwnedDatabaseError("Database ownership record is missing or invalid; refusing to proceed.") from error
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise OwnedDatabaseError("Database ownership record has an invalid database name.")
    if not isinstance(token, str) or not _TOKEN.fullmatch(token):
        raise OwnedDatabaseError("Database ownership record has an invalid ownership token.")
    if oid is not None and (type(oid) is not int or oid <= 0):
        raise OwnedDatabaseError("Database ownership record has an invalid database identity.")
    return DatabaseIdentity(name, token, oid)


def _write_identity(path: Path, identity: DatabaseIdentity) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, filename = tempfile.mkstemp(prefix=".database-identity-", dir=path.parent)
    temporary = Path(filename)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump({"name": identity.name, "token": identity.token, "oid": identity.oid}, file)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _lookup(connection, name: str):
    return connection.execute(
        "SELECT oid, datdba = (SELECT oid FROM pg_roles WHERE rolname = current_user), "
        "shobj_description(oid, 'pg_database') FROM pg_database WHERE datname = %s",
        (name,),
    ).fetchone()


def _verify(identity: DatabaseIdentity, row) -> int:
    if row is None:
        raise OwnedDatabaseError("The recorded CamMate database no longer exists.")
    oid, owned_by_role, comment = row
    if not owned_by_role or comment != _COMMENT_PREFIX + identity.token:
        raise OwnedDatabaseError("Database ownership could not be verified; refusing to modify it.")
    if identity.oid is not None and identity.oid != oid:
        raise OwnedDatabaseError("The recorded database identity has changed; refusing to modify it.")
    return oid


def _database_url(admin_dsn: str, name: str) -> str:
    parsed = urlsplit(admin_dsn)
    if parsed.scheme not in {"postgres", "postgresql"} or not parsed.path.strip("/") or parsed.fragment:
        raise OwnedDatabaseError("The PostgreSQL administration connection must be a database URL.")
    if any(key == "dbname" for key, _ in parse_qsl(parsed.query, keep_blank_values=True)):
        raise OwnedDatabaseError("The PostgreSQL administration URL cannot override the database name in its query.")
    return urlunsplit((parsed.scheme, parsed.netloc, "/" + name, parsed.query, ""))


def provision(admin_dsn: str, identity_path: Path) -> str:
    """Create or reopen this installation's database and return its connection string."""
    identity_path = Path(identity_path)
    try:
        with _lock_identity(identity_path):
            record_exists = identity_path.exists()
            if record_exists:
                identity = _read_identity(identity_path)
            else:
                identity = DatabaseIdentity("cammate_" + uuid.uuid4().hex, secrets.token_hex(32))
            target_url = _database_url(admin_dsn, identity.name)
            if not record_exists:
                _write_identity(identity_path, identity)
            with psycopg.connect(admin_dsn, autocommit=True, connect_timeout=5) as connection:
                if connection.execute("SELECT current_database()").fetchone()[0] == identity.name:
                    raise OwnedDatabaseError("The administration connection must use a different database.")
                row = _lookup(connection, identity.name)
                if row is None:
                    if identity.oid is not None:
                        raise OwnedDatabaseError("The recorded CamMate database no longer exists; refusing to replace it.")
                    connection.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(identity.name)))
                    connection.execute(
                        sql.SQL("COMMENT ON DATABASE {} IS {}").format(
                            sql.Identifier(identity.name), sql.Literal(_COMMENT_PREFIX + identity.token)
                        )
                    )
                    row = _lookup(connection, identity.name)
                oid = _verify(identity, row)
            if identity.oid is None:
                _write_identity(identity_path, DatabaseIdentity(identity.name, identity.token, oid))
            return target_url
    except psycopg.Error as error:
        raise OwnedDatabaseError(
            "Cannot provision the dedicated database; check PostgreSQL availability and CREATEDB permission."
        ) from error


def remove(admin_dsn: str, identity_path: Path) -> None:
    """Drop only the database whose ownership matches this installation's record."""
    identity_path = Path(identity_path)
    try:
        with _lock_identity(identity_path):
            identity = _read_identity(identity_path)
            if identity.oid is None:
                raise OwnedDatabaseError("Database creation did not complete; refusing to drop an unverified database.")
            with psycopg.connect(admin_dsn, autocommit=True, connect_timeout=5) as connection:
                if connection.execute("SELECT current_database()").fetchone()[0] == identity.name:
                    raise OwnedDatabaseError("The administration connection must use a different database.")
                _verify(identity, _lookup(connection, identity.name))
                connection.execute(sql.SQL("DROP DATABASE {}").format(sql.Identifier(identity.name)))
            identity_path.unlink()
    except psycopg.Error as error:
        raise OwnedDatabaseError(
            "Cannot remove the verified CamMate database; close its connections and check PostgreSQL access."
        ) from error
