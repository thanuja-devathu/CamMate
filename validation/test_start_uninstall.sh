#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python3 - "$PWD" <<'TESTS'
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import uuid

project = Path(sys.argv[1])
fixtures = project / "validation" / (".uninstall-fixtures-" + uuid.uuid4().hex)
fixtures.mkdir()
count = 0


def fixture(name, config=""):
    root = fixtures / name
    root.mkdir()
    shutil.copyfile(project / "start.sh", root / "start.sh")
    for directory in (
        "backend/app/__pycache__", "backend/.venv/lib",
        "backend/.pytest_cache", "frontend/src", "frontend/node_modules",
        "frontend/dist", "tools/node", "tools/ntfy", "tools/.node_download",
        "data/models", "logs", ".cache",
    ):
        path = root / directory
        path.mkdir(parents=True, exist_ok=True)
        (path / "fixture").write_text("app state")
    (root / ".env").write_text(config)
    (root / "backend/app/main.py").write_text("# source\n")
    (root / "frontend/src/index.js").write_text("// source\n")
    return root


def run(root, *args, overrides=None):
    environment = os.environ.copy()
    for key in ("DATA_DIR", "LOG_DIR", "CAMMATE_POSTGRES_ADMIN_DSN",
                "V2_POSTGRES_DSN", "CAMMATE_ENV_FILE"):
        environment.pop(key, None)
    # Containers may run tests as root; production still defaults to refusing root.
    environment["ALLOW_ROOT"] = "1"
    environment.update(overrides or {})
    return subprocess.run(
        ["bash", str(root / "start.sh"), *args],
        cwd=root, env=environment, stdin=subprocess.DEVNULL,
        capture_output=True, text=True, timeout=20,
        start_new_session=True,
    )


def check(condition, result=None):
    if not condition:
        raise AssertionError(result.stdout + result.stderr if result else "assertion failed")


try:
    root = fixture("remove", 'V2_POSTGRES_DSN="postgresql://secret@localhost/shared"\n')
    (root / "data/nested-link").symlink_to(project / "backend")
    result = run(root, "--uninstall", "--yes")
    check(result.returncode == 0, result)
    for removed in ("data", "logs", ".cache", "backend/.venv",
                    "frontend/node_modules", "frontend/dist", "tools/node",
                    "tools/ntfy", "backend/app/__pycache__"):
        check(not (root / removed).exists(), result)
    for kept in (".env", "start.sh", "backend/app/main.py", "frontend/src/index.js"):
        check((root / kept).is_file(), result)
    check("PostgreSQL is NOT cleared" in result.stdout and "secret" not in result.stdout, result)
    check((project / "backend").is_dir())
    check(run(root, "--uninstall", "--yes").returncode == 0)
    count += 1

    root = fixture("uninstall-command")
    result = run(root, "uninstall", "--yes")
    check(result.returncode != 0 and (root / "data").exists(), result)
    result = run(root, "uninstall", "--yes", "--purge-db")
    check(result.returncode == 0 and not (root / "data").exists(), result)
    check("PostgreSQL purge skipped" in result.stdout, result)
    count += 1

    root = fixture("purge-root", "V2_POSTGRES_DSN=postgresql://private@localhost/shared\n")
    (root / ".env.example").write_text("# source template\n")
    (root / ".env.inactive").write_text("# operator-owned inactive config\n")
    result = run(root, "--uninstall", "--purge-config", "--yes")
    check(result.returncode == 0 and not (root / ".env").exists(), result)
    check((root / ".env.example").exists() and (root / ".env.inactive").exists(), result)
    check((root / "backend/app/main.py").exists(), result)
    check("CONFIG PURGE" in result.stdout and "PostgreSQL is NOT cleared" in result.stdout, result)
    check("private" not in result.stdout, result)
    count += 1

    root = fixture("purge-active")
    (root / "operator.env").write_text("# active operator config\n")
    result = run(root, "--uninstall", "--yes",
                 overrides={"CAMMATE_ENV_FILE": str(root / "operator.env")})
    check(result.returncode == 0 and (root / "operator.env").exists() and (root / ".env").exists(), result)
    result = run(root, "--uninstall", "--yes", "--purge-config",
                 overrides={"CAMMATE_ENV_FILE": str(root / "operator.env")})
    check(result.returncode == 0 and not (root / "operator.env").exists() and not (root / ".env").exists(), result)
    count += 1

    root = fixture("purge-nested-config")
    (root / "data/operator.env").write_text("DATA_DIR=data\n")
    result = run(root, "--uninstall", "--yes", "--purge-config",
                 overrides={"CAMMATE_ENV_FILE": str(root / "data/operator.env")})
    check(result.returncode == 0 and not (root / "data").exists() and not (root / ".env").exists(), result)
    count += 1

    root = fixture("purge-no-confirmation")
    for args in (("--purge-config",), ("--uninstall", "--purge-config"),
                 ("--uninstall", "--purge-config", "--purge-config", "--yes")):
        result = run(root, *args)
        check(result.returncode != 0 and (root / ".env").exists() and (root / "data").exists(), result)
    count += 1

    root = fixture("purge-db-missing-dsn")
    (root / "data/.cammate-database.json").write_text("fixture ownership record")
    for args in (("--purge-db",), ("--uninstall", "--purge-db", "--yes"),
                 ("--uninstall", "--purge-db", "--purge-db", "--yes")):
        result = run(root, *args)
        check(result.returncode != 0 and (root / ".env").exists() and (root / "data").exists(), result)
    count += 1

    root = fixture("purge-db-failure", "V2_POSTGRES_DSN=postgresql://private-secret@localhost/shared\n")
    (root / "data/.cammate-database.json").write_text("fixture ownership record")
    helper = root / "backend/tools/drop_owned_database.py"
    helper.parent.mkdir()
    # Mock helper failure: no driver import and no network/database access.
    helper.write_text("raise SystemExit(1)\n")
    result = run(root, "--uninstall", "--purge-db", "--purge-config", "--yes")
    check(result.returncode != 0 and "no local paths removed" in result.stderr, result)
    check("private-secret" not in result.stdout + result.stderr, result)
    check((root / ".env").exists() and (root / "data").exists() and (root / "backend/.venv").exists(), result)
    count += 1

    root = fixture("purge-db-success", "V2_POSTGRES_DSN=postgresql://fixture-secret@localhost/mock\n")
    (root / "data/.cammate-database.json").write_text("fixture ownership record")
    helper = root / "backend/tools/drop_owned_database.py"
    helper.parent.mkdir()
    # Mock the database operation, verifying credentials arrive only via stdin
    # and configuration/dependencies still exist before local removal.
    helper.write_text(
        "import json, sys\nfrom pathlib import Path\n"
        "root = Path(__file__).resolve().parents[2]\n"
        "assert (root / '.env').is_file()\n"
        "assert (root / 'backend/.venv').is_dir()\n"
        "payload = json.load(sys.stdin)\n"
        "assert payload['dsn'].startswith('postgresql://fixture-secret')\n"
        "assert payload['identity_path'] == str(root / 'data/.cammate-database.json')\n"
        "print('Mock PostgreSQL owned-database removal completed.')\n"
    )
    result = run(root, "--uninstall", "--purge-db", "--purge-config")
    check(result.returncode != 0 and (root / ".env").exists() and (root / "data").exists(), result)
    result = run(root, "--uninstall", "--purge-db", "--purge-config", "--yes")
    check(result.returncode == 0 and "Mock PostgreSQL" in result.stdout, result)
    check(not (root / ".env").exists() and not (root / "data").exists() and not (root / "backend/.venv").exists(), result)
    check(helper.is_file() and "fixture-secret" not in result.stdout + result.stderr, result)
    count += 1

    root = fixture("purge-db-no-record", "V2_POSTGRES_DSN=postgresql://do-not-connect@shared/database\n")
    result = run(root, "--uninstall", "--purge-db", "--yes")
    check(result.returncode == 0 and "PostgreSQL purge skipped" in result.stdout, result)
    check((root / ".env").exists() and "do-not-connect" not in result.stdout + result.stderr, result)
    count += 1

    root = fixture("preserve-ownership-record")
    record = root / "data/.cammate-database.json"
    record.write_text("fixture ownership record")
    result = run(root, "--uninstall", "--yes")
    check(result.returncode != 0 and record.exists(), result)
    result = run(root, "uninstall", "--yes", "--purge-db")
    check(result.returncode != 0 and record.exists() and (root / "backend/.venv").exists(), result)
    check("CAMMATE_POSTGRES_ADMIN_DSN is required" in result.stderr, result)
    count += 1

    root = fixture("owned-database", "CAMMATE_POSTGRES_ADMIN_DSN=postgresql://fixture@localhost/postgres\n")
    (root / "data/.cammate-database.json").write_text("fixture ownership record")
    helper = root / "backend/tools/drop_owned_database.py"
    helper.parent.mkdir()
    helper.write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        "payload = json.load(sys.stdin)\n"
        "assert Path(payload['identity_path']).exists()\n"
        "print('Mock verified deletion executed.')\n"
    )
    result = run(root, "uninstall", "--yes", "--purge-db")
    check(result.returncode == 0 and "Mock verified deletion executed." in result.stdout, result)
    check(not (root / "data").exists(), result)
    count += 1

    root = fixture("additional-ownership-record", "V2_POSTGRES_DSN=postgresql://unused@localhost/postgres\n")
    record = root / "data/other/.cammate-database.json"
    record.parent.mkdir()
    record.write_text("another installation")
    result = run(root, "--uninstall", "--yes", "--purge-db")
    check(result.returncode != 0 and record.exists() and (root / "data").exists(), result)
    count += 1

    root = fixture("purge-source-refused")
    result = run(root, "--uninstall", "--yes", "--purge-config",
                 overrides={"CAMMATE_ENV_FILE": str(root / "backend/app/main.py")})
    check(result.returncode != 0 and (root / "backend/app/main.py").exists() and (root / ".env").exists(), result)
    count += 1

    root = fixture("purge-template-refused")
    (root / ".env.example").write_text("# source template\n")
    result = run(root, "--uninstall", "--yes", "--purge-config",
                 overrides={"CAMMATE_ENV_FILE": str(root / ".env.example")})
    check(result.returncode != 0 and (root / ".env.example").exists() and (root / "data").exists(), result)
    count += 1

    root = fixture("nested-operator-config")
    (root / "data/operator.env").write_text("DATA_DIR=data\n")
    result = run(root, "--uninstall", "--yes",
                 overrides={"CAMMATE_ENV_FILE": str(root / "data/operator.env")})
    check(result.returncode != 0 and (root / "data/operator.env").exists(), result)
    count += 1

    root = fixture("unconfirmed")
    for args in (("--uninstall",), ("--yes",), ("--uninstall", "--force")):
        result = run(root, *args)
        check(result.returncode != 0 and (root / "data/models/fixture").exists(), result)
    check(run(root, "--help").returncode == 0)
    check((root / ".env").read_text() == "")
    count += 1

    root = fixture("no-config")
    (root / ".env").unlink()
    result = run(root, "--help")
    check(result.returncode == 0 and not (root / ".env").exists(), result)
    result = run(root, "--uninstall", "--yes")
    check(result.returncode == 0 and not (root / ".env").exists(), result)
    count += 1

    outside = fixtures / "outside"
    outside.mkdir()
    (outside / "keep").write_text("not app-owned")
    root = fixture("purge-external-refused")
    (outside / "operator.env").write_text("# external config\n")
    (root / ".env").unlink()
    (root / ".env").symlink_to(outside / "operator.env")
    result = run(root, "--uninstall", "--yes", "--purge-config")
    check(result.returncode != 0 and (outside / "operator.env").exists() and (root / "data").exists(), result)
    count += 1

    root = fixture("external", f'DATA_DIR="{outside}"\nLOG_DIR=../outside\n')
    result = run(root, "--uninstall", "--yes")
    check(result.returncode == 0 and (outside / "keep").exists(), result)
    check("DATA_DIR" in result.stdout and "LOG_DIR" in result.stdout, result)
    count += 1

    root = fixture("protected", "DATA_DIR=backend/app\nLOG_DIR=frontend/src\n")
    result = run(root, "--uninstall", "--yes")
    check((root / "backend/app/main.py").exists() and (root / "frontend/src/index.js").exists(), result)
    check(result.returncode == 0, result)
    count += 1

    for target in ("data", "backend/.venv", "tools"):
        root = fixture("link-" + target.replace("/", "-"))
        shutil.rmtree(root / target)
        (root / target).symlink_to(outside, target_is_directory=True)
        result = run(root, "--uninstall", "--yes")
        check(result.returncode != 0 and (outside / "keep").exists(), result)
        check((root / "logs/fixture").exists(), result)
        count += 1

    root = fixture("configured", 'DATA_DIR="data/custom data"\n')
    custom = root / "data/custom data"
    custom.mkdir()
    (root / "data/.cammate-launcher.json").write_text(json.dumps({"pid": 2147483647, "start": "0"}))
    result = run(root, "--uninstall", "--yes")
    check(result.returncode == 0 and not custom.exists() and not (root / "data").exists(), result)
    count += 1

    root = fixture("invalid-pid")
    (root / "data/.cammate-launcher.json").write_text("not JSON")
    result = run(root, "--uninstall", "--yes")
    check(result.returncode != 0 and (root / "data").exists(), result)
    count += 1

    root = fixture("live-pid")
    own_stat = Path(f"/proc/{os.getpid()}/stat").read_text().rsplit(")", 1)[1].split()
    (root / "data/.cammate-launcher.json").write_text(json.dumps({"pid": os.getpid(), "start": own_stat[19]}))
    result = run(root, "--uninstall", "--yes")
    check(result.returncode != 0 and (root / "data").exists(), result)
    count += 1

    root = fixture("live-backend")
    # A bounded fixture process exits on its own; tests never signal any process.
    process = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(2)", "uvicorn", "app.main:app"],
        cwd=root / "backend",
    )
    try:
        result = run(root, "--uninstall", "--yes")
        check(result.returncode != 0 and "App-owned process" in result.stderr, result)
        check((root / "data").exists(), result)
    finally:
        process.wait(timeout=10)
    count += 1

    root = fixture("live-library-user")
    process = subprocess.Popen(
        ["bash", "-c", 'exec -a "$1" sleep 2', "fixture", str(root / "backend/.venv/bin/python")],
        cwd=root,
    )
    try:
        result = run(root, "--uninstall", "--yes")
        check(result.returncode != 0 and (root / "backend/.venv").exists(), result)
    finally:
        process.wait(timeout=10)
    count += 1

    root = fixture("live-rooted-legacy")
    process = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(2)", "uvicorn", "app.main:app",
         "--app-dir", str(root / "backend")],
        cwd=fixtures,
    )
    try:
        result = run(root, "--uninstall", "--yes", "--purge-config")
        check(result.returncode != 0 and "App-owned process" in result.stderr, result)
        check((root / ".env").exists() and (root / "data").exists(), result)
    finally:
        process.wait(timeout=10)
    count += 1

    print(f"PASS: {count} uninstall fixture scenarios; real application untouched.")
finally:
    shutil.rmtree(fixtures)
TESTS
