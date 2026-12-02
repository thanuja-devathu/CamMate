"""Startup check run by start.sh before anything is launched.

Validates the configuration, prepares logging and creates/migrates the dedicated PostgreSQL database, then prints the settings start.sh needs
(one value per line, in the order start.sh reads them). Exits with status 1 and a readable FATAL message on any problem.
"""
import logging
import sys

from .config import ConfigError, get_settings
from .logging_setup import setup_logging
from core import storage
from core.database import PostgresDatabase

log = logging.getLogger("preflight")


def launcher_values(settings) -> list:
    return [
        settings.app_env, settings.host, settings.port, settings.frontend_host, settings.frontend_port,
        settings.ollama_url, settings.ollama_model, int(settings.yolo_enabled), int(settings.ntfy_enabled),
        int(settings.ntfy_local), settings.ntfy_port, settings.ntfy_server_url, settings.ntfy_public_url,
        int(settings.ntfy_ios_relay), settings.log_dir, settings.log_max_mb, settings.log_backup_count,
        int(settings.face_restore_enabled),
    ]


def main() -> int:
    try:
        settings = get_settings()
    except ConfigError as error:
        print(f"FATAL [preflight] {error}", file=sys.stderr)
        return 1
    setup_logging(settings)
    database = PostgresDatabase(settings)
    try:
        applied = storage.prepare(settings, database)
    except storage.STORAGE_ERRORS as error:
        log.critical("The CamMate database is not ready: %s", error)
        return 1
    finally:
        database.close()
    log.info("Configuration valid (environment: %s); PostgreSQL database ready%s",
             settings.app_env, f" (applied migrations: {', '.join(applied)})" if applied else "")
    for value in launcher_values(settings):
        if "\n" in str(value) or "\r" in str(value):
            log.critical("Settings cannot contain newlines")
            return 1
        print(value)
    return 0


if __name__ == "__main__":
    sys.exit(main())
