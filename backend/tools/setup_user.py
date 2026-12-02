"""Set the dashboard administrator password in the one configuration file (stores only a scrypt hash).

Run through the launcher:  bash start.sh setup-user
"""

import getpass
import os
import shutil
import sys
import tempfile
from pathlib import Path

from dotenv import set_key

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import ENV_FILE, Settings  # noqa: E402
from core.auth import hash_login_password  # noqa: E402


def write_credentials(path: Path, username: str, password_hash: str) -> None:
    """Replace the credentials in `path` atomically, keeping every other setting and the file's permissions."""
    descriptor, temporary_name = tempfile.mkstemp(prefix=".cammate-config-", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as target, path.open("rb") as source:
            shutil.copyfileobj(source, target)
        shutil.copymode(path, temporary)
        set_key(str(temporary), "CAMMATE_LOGIN_USERNAME", username)
        set_key(str(temporary), "CAMMATE_LOGIN_PASSWORD_HASH", password_hash)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> int:
    if not sys.stdin.isatty():
        print("Admin setup needs an interactive terminal.", file=sys.stderr)
        return 1
    if not ENV_FILE.is_file():
        print(f"{ENV_FILE} does not exist; run 'bash start.sh start' once to create it.", file=sys.stderr)
        return 1
    username = Settings().cammate_login_username
    password = getpass.getpass(f"New password for {username}: ")
    if password != getpass.getpass("Confirm password: "):
        print("Passwords do not match.", file=sys.stderr)
        return 1
    try:
        password_hash = hash_login_password(password)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1
    write_credentials(ENV_FILE, username, password_hash)
    print(f"Admin account '{username}' configured. Restart CamMate (bash start.sh stop && bash start.sh start) to apply it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
