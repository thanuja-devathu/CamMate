"""Drop a PostgreSQL database only when its installation ownership is verified."""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.owned_database import OwnedDatabaseError, remove


def main() -> int:
    try:
        payload = json.load(sys.stdin)
        dsn, identity_path = payload["dsn"], payload["identity_path"]
        if not isinstance(dsn, str) or not dsn.strip() or not isinstance(identity_path, str):
            raise ValueError("Database administration settings are invalid.")
        remove(dsn, Path(identity_path))
    except (ValueError, KeyError, TypeError, OSError, OwnedDatabaseError) as error:
        print(f"Dedicated database removal refused or failed: {error}", file=sys.stderr)
        return 1
    print("Verified CamMate-owned PostgreSQL database removed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
