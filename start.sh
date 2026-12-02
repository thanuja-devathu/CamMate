#!/usr/bin/env bash
# The single control script for CamMate. Run it as a NORMAL user (no sudo needed):
#
#     bash start.sh start | stop | status | setup-user | uninstall      (--help lists the options)
#
# Everything is configured in the one file `.env` (created from `.env.example` on the first run).
#   APP_ENV=production   (default) the backend serves the built React UI on one port
#   APP_ENV=development  backend auto-reload + Vite dev server with hot reload
#
# `start` does, in order: check Python -> create the virtualenv and install dependencies -> validate `.env`, create and
# migrate CamMate's own PostgreSQL database -> install YOLO and face-restoration dependencies -> start the optional local
# ntfy server -> check Ollama -> build the UI -> launch. It is safe to re-run: finished steps are skipped.
# Nothing outside this folder is modified except CamMate's own database; no system service is installed, stopped or restarted.
#
# Log files (size-rotated, location and limits come from .env): logs/start.log (this script), logs/app.log (backend).
set -Eeuo pipefail
cd "$(dirname "$0")"

# Creates .env from the template (owner-only) with a fresh signing secret. Never overwrites an existing file.
create_env() {
  [ -f .env.example ] || { echo ".env is missing and there is no .env.example to create it from." >&2; return 1; }
  [ ! -e .env ] || return 0
  (umask 077 && cp .env.example .env)
  python3 - <<'GENERATE_SECRET'
import re
import secrets
from pathlib import Path

path = Path(".env")
text = re.sub(r"(?m)^CAMMATE_JWT_SECRET=$", "CAMMATE_JWT_SECRET=" + secrets.token_urlsafe(48), path.read_text(), count=1)
path.write_text(text)
GENERATE_SECRET
}

if [ "${1:-}" = "start" ]; then
  shift
  [ "$#" -eq 0 ] || { echo "Usage: bash start.sh start" >&2; exit 2; }
fi

if [ "${1:-}" = "status" ] || [ "${1:-}" = "stop" ]; then
  [ "$#" -eq 1 ] || { echo "Unexpected arguments." >&2; exit 2; }
  command -v python3 >/dev/null || { echo "Lifecycle commands require python3." >&2; exit 1; }
  exec python3 backend/tools/lifecycle.py "$1"
fi

if [ "${1:-}" = "setup-user" ]; then
  [ "$#" -eq 1 ] || { echo "Unexpected arguments." >&2; exit 2; }
  command -v python3 >/dev/null || { echo "python3 (3.10 or newer) is required." >&2; exit 1; }
  create_env || exit 1
  if [ ! -x backend/.venv/bin/python ]; then
    echo "Creating the Python environment in backend/.venv"
    python3 -m venv backend/.venv || { echo "Could not create the virtualenv (on Debian/Ubuntu install python3-venv)." >&2; exit 1; }
  fi
  if [ ! -f backend/.venv/.installed ] || [ backend/requirements.txt -nt backend/.venv/.installed ]; then
    echo "Installing backend dependencies"
    backend/.venv/bin/python -m pip install --progress-bar off -r backend/requirements.txt || exit 1
    touch backend/.venv/.installed
  fi
  cd backend && exec .venv/bin/python -m tools.setup_user
fi

if [ "${1:-}" = "uninstall" ]; then
  shift
  EXPLICIT_DATABASE_PURGE=0
  CONFIRM_WITHOUT_PROMPT=0
  for OPTION in "$@"; do
    [ "$OPTION" != "--purge-db" ] || EXPLICIT_DATABASE_PURGE=1
    [ "$OPTION" != "--yes" ] || CONFIRM_WITHOUT_PROMPT=1
  done
  if [ "$CONFIRM_WITHOUT_PROMPT" -eq 1 ] && [ "$EXPLICIT_DATABASE_PURGE" -eq 0 ]; then
    echo "For unattended uninstall, specify both --yes and --purge-db to confirm database removal." >&2
    exit 2
  fi
  if [ "$EXPLICIT_DATABASE_PURGE" -eq 0 ]; then
    set -- --uninstall --purge-db "$@"
  else
    set -- --uninstall "$@"
  fi
fi

# Handle lifecycle options before logging, configuration creation, or dependency setup.
if [ "$#" -gt 0 ]; then
  case "$1" in
    --help|-h)
      [ "$#" -eq 1 ] || { echo "Unexpected arguments." >&2; exit 2; }
      cat <<'HELP'
Usage: bash start.sh [start | stop | status | setup-user | --help | uninstall [--yes --purge-db] [--purge-config] | --uninstall [--yes] [--purge-config] [--purge-db]]
  start            Install missing app dependencies and start in the foreground (also the default).
  stop             Stop only the launcher and processes it started.
  status           Report whether this checkout's launcher is running.
  setup-user       Set the dashboard administrator password in .env (interactive).
  --uninstall      Preview and remove app-local data, caches, builds and dependencies.
  --yes            Confirm uninstall without a terminal prompt (destructive).
  --purge-config   Also remove checkout .env and the active app .env configuration.
  --purge-db       Drop only a verified CamMate-owned PostgreSQL database.
  uninstall        Remove local app state and the verified owned database after confirmation.
Source files and config are preserved by default. Stop app services yourself first.
Shared services, Ollama models and external files are never touched.
PostgreSQL data is retained unless --purge-db is explicitly confirmed.
See docs/START_SCRIPT.md for the deletion scope and external database cleanup.
HELP
      exit 0
      ;;
    --uninstall)
      UNINSTALL_YES=0
      UNINSTALL_PURGE_CONFIG=0
      UNINSTALL_PURGE_DB=0
      shift
      for OPTION in "$@"; do
        case "$OPTION" in
          --yes) [ "$UNINSTALL_YES" -eq 0 ] || { echo "Duplicate --yes." >&2; exit 2; }; UNINSTALL_YES=1 ;;
          --purge-config) [ "$UNINSTALL_PURGE_CONFIG" -eq 0 ] || { echo "Duplicate --purge-config." >&2; exit 2; }; UNINSTALL_PURGE_CONFIG=1 ;;
          --purge-db) [ "$UNINSTALL_PURGE_DB" -eq 0 ] || { echo "Duplicate --purge-db." >&2; exit 2; }; UNINSTALL_PURGE_DB=1 ;;
          *) echo "Usage: bash start.sh --uninstall [--yes] [--purge-config] [--purge-db]" >&2; exit 2 ;;
        esac
      done
      if [ "$(id -u)" = "0" ] && [ "${ALLOW_ROOT:-0}" != "1" ]; then
        echo "Run uninstall as the normal application owner, without sudo." >&2
        exit 1
      fi
      command -v python3 >/dev/null || { echo "Uninstall requires system python3 (no app dependencies)." >&2; exit 1; }
      exec python3 - "$PWD" "$UNINSTALL_YES" "$UNINSTALL_PURGE_CONFIG" "$UNINSTALL_PURGE_DB" <<'UNINSTALL'
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

root = Path(sys.argv[1]).resolve()
confirmed = sys.argv[2] == "1"
purge_config = sys.argv[3] == "1"
purge_db = sys.argv[4] == "1"


def fail(message):
    raise ValueError(message)


def below(path, parent):
    return path != parent and parent in path.parents


def scoped(path):
    absolute = Path(os.path.abspath(path))
    resolved = absolute.resolve()
    if not below(absolute, root) or not below(resolved, root):
        return False
    current = absolute
    while current != root:
        if current.is_symlink():
            fail(f"Refusing symlink deletion target: {absolute.relative_to(root)}")
        current = current.parent
    return True


def settings():
    values = {}
    env_file = Path(os.environ.get("CAMMATE_ENV_FILE", root / ".env"))
    if not env_file.is_absolute():
        env_file = root / env_file
    if not scoped(env_file):
        fail("Configuration file must be inside this checkout; external configuration is not read.")
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if line.startswith("export "):
                line = line[7:]
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            if key.strip() not in {
                "DATA_DIR", "LOG_DIR", "CAMMATE_POSTGRES_ADMIN_DSN", "V2_POSTGRES_DSN",
            }:
                continue
            tokens = shlex.split(value, comments=True)
            if len(tokens) > 1:
                fail(f"Invalid quoted configuration value for {key.strip()}.")
            values[key.strip()] = tokens[0] if tokens else ""
    for key in ("DATA_DIR", "LOG_DIR", "CAMMATE_POSTGRES_ADMIN_DSN", "V2_POSTGRES_DSN"):
        if key in os.environ:
            values[key] = os.environ[key]
    return values, env_file


def check_processes(runtime_dirs):
    proc = Path("/proc")
    if not proc.is_dir():
        fail("Cannot verify running services: Linux /proc is required.")
    for runtime in runtime_dirs:
        record_file = runtime / ".cammate-launcher.json"
        if not record_file.exists():
            continue
        if not scoped(record_file):
            fail("Cannot safely inspect the launcher record.")
        try:
            record = json.loads(record_file.read_text())
            pid = record["pid"]
            if type(pid) is not int or pid <= 1 or not isinstance(record["start"], str):
                fail("Invalid launcher record; resolve it manually before uninstall.")
            stat_file = proc / str(pid) / "stat"
            if stat_file.exists():
                fields = stat_file.read_text().rsplit(")", 1)[1].split()
                if fields[0] != "Z":
                    fail(f"Launcher PID {pid} is still live or reused; run 'bash start.sh stop' first.")
        except (KeyError, TypeError, json.JSONDecodeError):
            fail("Invalid launcher record; resolve it manually before uninstall.")
    for entry in proc.iterdir():
        if not entry.name.isdigit() or int(entry.name) in (os.getpid(), os.getppid()):
            continue
        args = []
        try:
            args = entry.joinpath("cmdline").read_bytes().decode(errors="replace").split("\0")
            if not args[0]:
                continue
            cwd = entry.joinpath("cwd").resolve(strict=True)
            executable = Path(os.path.abspath(cwd / args[0]))
            local_python = executable and below(executable, root / "backend" / ".venv")
            local_tool = executable == root / "tools" / "ntfy" / "ntfy"
            backend = cwd == root / "backend" and (
                "app.main:app" in args
                or "-m" in args and any(arg.startswith("app.") for arg in args)
            )
            frontend = any(
                arg.startswith(str(root / "frontend" / "node_modules") + "/")
                for arg in args
            ) or cwd == root / "frontend" and any("vite" in arg for arg in args[:3])
            startup = cwd == root and any(arg in ("start.sh", "./start.sh", str(root / "start.sh")) for arg in args[1:])
            rooted_backend = "app.main:app" in args and any(
                arg in (str(root / "backend"), "--app-dir=" + str(root / "backend"))
                for arg in args
            )
            source_command = any(
                arg.startswith(str(root / "backend") + "/") and arg.endswith(".py")
                for arg in args[1:]
            )
            if local_python or local_tool or backend or frontend or startup or rooted_backend or source_command:
                fail(f"App-owned process PID {entry.name} is running. Stop it yourself before uninstall.")
        except FileNotFoundError:
            continue
        except PermissionError:
            if any(arg.startswith(str(root) + "/") for arg in args):
                fail(f"Cannot verify process PID {entry.name}; refusing uninstall.")


try:
    if root in (Path("/"), Path.home().resolve()) or not (root / "backend").is_dir() or not (root / "frontend").is_dir():
        fail("Uninstall must run from a source checkout, not a filesystem or home root.")
    config, env_file = settings()
    data_dir = Path(config.get("DATA_DIR") or root / "data")
    if not data_dir.is_absolute():
        data_dir = root / data_dir
    identity_file = Path(os.path.abspath(data_dir)) / ".cammate-database.json"
    records = []
    data_root = root / "data"
    if data_root.is_dir() and not data_root.is_symlink():
        def ownership_walk_error(error):
            fail(f"Cannot inspect data directory for ownership records: {error}")
        for current, children, names in os.walk(data_root, followlinks=False, onerror=ownership_walk_error):
            if ".cammate-database.json" in children:
                fail("Database ownership record is not a regular file; nothing removed.")
            children[:] = [name for name in children if not (Path(current) / name).is_symlink()]
            if ".cammate-database.json" in names:
                records.append(Path(current) / ".cammate-database.json")
    if records and (not purge_db or records != [identity_file]):
        fail("Database ownership records would be removed without verified database deletion; nothing removed.")
    if purge_db and not records:
        print("PostgreSQL purge skipped: this installation has not created a database, so there is nothing to remove.")
        purge_db = False
    admin_dsn = config.get("CAMMATE_POSTGRES_ADMIN_DSN") or config.get("V2_POSTGRES_DSN", "")
    if purge_db and not admin_dsn.strip():
        fail("CAMMATE_POSTGRES_ADMIN_DSN is required for --purge-db; nothing removed.")
    if purge_db and (not scoped(identity_file) or not below(identity_file, root / "data")):
        fail("Database ownership record must be inside the checkout data directory; nothing removed.")
    directories = [
        root / "backend/.venv", root / "backend/.pytest_cache",
        root / "frontend/node_modules", root / "frontend/dist",
        root / "tools/node", root / "tools/.node_download", root / "tools/ntfy",
        root / "data", root / "logs", root / ".cache",
        root / ".pytest_cache",
    ]
    namespaces = [root / name for name in ("data", "logs", ".cache")]
    files = []
    if purge_config:
        if env_file.name == ".env.example" or not (
            env_file.name == ".env" or env_file.name.endswith(".env")
            or env_file.name.startswith(".env.")
        ):
            fail("Config purge accepts only the active app .env file, never source files or .env.example.")
        files.extend([root / ".env", env_file])
    runtime_dirs = [root / "data"]
    excluded = []
    for key in ("DATA_DIR", "LOG_DIR"):
        value = config.get(key)
        if not value:
            continue
        path = Path(value)
        if not path.is_absolute():
            path = root / path
        path = Path(os.path.abspath(path))
        if not (scoped(path) and any(path == ns or below(path, ns) for ns in namespaces)):
            excluded.append(key)
            continue
        directories.append(path)

    # Discover bytecode only in source areas; do not traverse dependency trees or links.
    for source in ("backend/app", "backend/api", "backend/core", "backend/repositories",
                   "backend/services", "backend/tests", "backend/tools", "scripts", "validation"):
        base = root / source
        if not base.exists():
            continue
        if not scoped(base):
            fail("Source cache discovery escaped the checkout.")
        for current, children, names in os.walk(base, followlinks=False):
            children[:] = [name for name in children if not (Path(current) / name).is_symlink()]
            if "__pycache__" in children:
                directories.append(Path(current) / "__pycache__")
                children.remove("__pycache__")

    targets = sorted(set(directories + files), key=lambda path: (len(path.parts), str(path)))
    selected = []
    for path in targets:
        if not scoped(path):
            fail(f"Deletion target escapes checkout: {path.name}")
        if any(path == parent or below(path, parent) for parent in selected if parent in directories):
            continue
        if path.exists():
            if path in files and not path.is_file():
                fail("Whitelisted file target is not a regular file.")
            selected.append(path)
    if not purge_config and any(env_file == path or below(env_file, path) for path in selected):
        fail("Active operator configuration is inside a deletion target. Move it outside generated directories first.")
    # Refuse mount points before any deletion, including bind mounts.
    mounts = []
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        mounts.append(Path(line.split()[4].replace("\\040", " ").replace("\\134", "\\")))
    for path in selected:
        if any(mount == path or below(mount, path) for mount in mounts):
            fail(f"Mounted filesystem inside deletion target: {path.relative_to(root)}")
    check_processes(runtime_dirs)
    print("Uninstall permanently removes these app-owned paths:")
    for path in selected:
        print(f"  {path.relative_to(root)}")
    print("Preserved: source checkout and shared services/models, including everything Ollama.")
    if not purge_db:
        print("Preserved: PostgreSQL and all external databases.")
    if purge_config:
        print("CONFIG PURGE: checkout .env and the active app .env configuration will also be removed.")
    else:
        print("Preserved: .env and active operator configuration (use --purge-config to opt in).")
    if excluded:
        print("Excluded non-whitelisted configured paths: " + ", ".join(excluded))
    if purge_db:
        print("DATABASE PURGE: drop only the verified database created by this installation.")
    elif config.get("V2_POSTGRES_DSN"):
        print("PostgreSQL is NOT cleared. Use --purge-db to drop only a verified CamMate-owned database.")
    if not confirmed:
        try:
            with open("/dev/tty", "r+") as terminal:
                terminal.write("Type UNINSTALL to confirm data" + (" AND CONFIG" if purge_config else "") + " removal: ")
                terminal.flush()
                answer = terminal.readline().strip()
        except OSError:
            fail("No terminal confirmation available. Use --uninstall --yes only after reviewing the deletion scope.")
        if answer != "UNINSTALL":
            fail("Uninstall cancelled; nothing removed.")
        if purge_db:
            with open("/dev/tty", "r+") as terminal:
                terminal.write("Type PURGE DB to confirm PostgreSQL app-data removal: ")
                terminal.flush()
                if terminal.readline().strip() != "PURGE DB":
                    fail("Database purge cancelled; nothing removed.")
    check_processes(runtime_dirs)
    if purge_db:
        helper = root / "backend/tools/drop_owned_database.py"
        if not scoped(helper) or not helper.is_file():
            fail("Database purge helper is missing/unsafe; nothing removed.")
        interpreter = root / "backend/.venv/bin/python"
        if not interpreter.is_file():
            interpreter = Path(sys.executable)
        try:
            result = subprocess.run(
                [str(interpreter), str(helper)],
                input=json.dumps({"dsn": admin_dsn, "identity_path": str(identity_file)}),
                text=True, capture_output=True, timeout=60,
            )
        except subprocess.TimeoutExpired:
            fail("PostgreSQL purge timed out; no local paths removed. Verify database state before retrying.")
        if result.returncode != 0:
            fail("PostgreSQL removal failed (missing driver, unverified ownership, active connections or connection failure); no local paths removed. Check the ownership record and database access.")
        print(result.stdout.strip())
    for path in selected:
        if not scoped(path):
            fail("Deletion target changed; refusing uninstall.")
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
    print("Uninstall complete. Run bash start.sh to reinstall app dependencies.")
except (OSError, ValueError) as error:
    print(f"Uninstall refused/failed: {error}", file=sys.stderr)
    sys.exit(1)
UNINSTALL
      ;;
    *) echo "Unknown option: $1. Use bash start.sh --help." >&2; exit 2 ;;
  esac
fi

VENV=backend/.venv
PY="$PWD/$VENV/bin/python"
NTFY_VERSION=2.37.2   # pinned; the download is verified against the release checksums
NTFY_PID=""
VITE_PID=""
BACKEND_PID=""
LAUNCH_REGISTERED=0
LAUNCH_LOG="logs/start.log"
LAUNCH_LOG_MAX_MB=10
LAUNCH_LOG_BACKUPS=5

# ---- logging: console + file, "ISO-8601 LEVEL [module] message" ---------------------------------------------------
emit() {
  local level="$1" module="$2"; shift 2
  local line
  line="$(date +%Y-%m-%dT%H:%M:%S%z) $(printf '%-5s' "$level") [$module] $*"
  mkdir -p "$(dirname "$LAUNCH_LOG")" 2>/dev/null || true
  if [ "$level" = "ERROR" ] || [ "$level" = "FATAL" ]; then echo "$line" >&2; else echo "$line"; fi
  echo "$line" >> "$LAUNCH_LOG" 2>/dev/null || true
}

log() {
  local level="$1"; shift
  emit "$level" start "$@"
}

# Runs a command with its stdout/stderr shown in the terminal AND appended to the launch log (one line each).
# Returns the command's own exit status.
run_logged() {
  local module="$1"; shift
  "$@" 2>&1 | while IFS= read -r output_line; do
    if [ -n "$output_line" ]; then emit INFO "$module" "$output_line"; fi
  done
}

rotate_launch_log() {
  local max_bytes=$((LAUNCH_LOG_MAX_MB * 1024 * 1024)) index
  if [ ! -f "$LAUNCH_LOG" ] || [ "$(stat -c %s "$LAUNCH_LOG")" -lt "$max_bytes" ]; then return 0; fi
  for ((index = LAUNCH_LOG_BACKUPS - 1; index >= 1; index--)); do
    if [ -f "$LAUNCH_LOG.$index" ]; then mv -f "$LAUNCH_LOG.$index" "$LAUNCH_LOG.$((index + 1))"; fi
  done
  mv -f "$LAUNCH_LOG" "$LAUNCH_LOG.1"
}

on_error() {
  local exit_code="$1" line_number="$2" failed_command="$3"
  trap - ERR
  log FATAL "start.sh stopped at line $line_number (exit code $exit_code) while running: $failed_command"
  log FATAL "Details are in $LAUNCH_LOG. Fix the problem above and run 'bash start.sh' again."
}
trap 'on_error $? $LINENO "$BASH_COMMAND"' ERR

die() {
  trap - ERR
  log FATAL "$*"
  exit 1
}

cleanup() {
  # Only stop the processes THIS script started.
  CHILD_SHUTDOWN_FAILED=0
  for CHILD_PID in "$VITE_PID" "$NTFY_PID" "$BACKEND_PID"; do
    if [ -n "$CHILD_PID" ]; then
      python3 backend/tools/lifecycle.py stop-child "$CHILD_PID" || {
        log ERROR "Could not safely stop child PID $CHILD_PID."
        CHILD_SHUTDOWN_FAILED=1
      }
    fi
  done
  if [ "$LAUNCH_REGISTERED" -eq 1 ]; then
    if [ "$CHILD_SHUTDOWN_FAILED" -eq 1 ]; then
      python3 backend/tools/lifecycle.py unregister "$$" failed || log ERROR "Could not record the incomplete shutdown."
    else
      python3 backend/tools/lifecycle.py unregister "$$" || log ERROR "Could not remove the launcher record."
    fi
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if [ "$(id -u)" = "0" ] && [ "${ALLOW_ROOT:-0}" != "1" ]; then
  die "Run this WITHOUT sudo ('bash start.sh'). Nothing here needs root, and running the web app, video decoding and uploads as root is a needless security risk. (Override at your own risk with ALLOW_ROOT=1.)"
fi

command -v python3 >/dev/null || die "python3 (3.10 or newer) is required but was not found."
python3 backend/tools/lifecycle.py register "$$" || die "Could not register this launcher."
LAUNCH_REGISTERED=1

# ---- configuration file --------------------------------------------------------------------------------------
if [ ! -f .env ]; then
  create_env || die "Could not create .env."
  log INFO "Created .env from .env.example with a new JWT secret. Set CAMMATE_POSTGRES_ADMIN_DSN and OLLAMA_URL there, then run 'bash start.sh setup-user'."
fi

# ---- Python, virtualenv, backend dependencies ------------------------------------------------------------------
command -v python3 >/dev/null || die "python3 (3.10 or newer) is required but was not found. Install it with your system's package manager."
python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' \
  || die "Python 3.10 or newer is required (found $(python3 -c 'import platform; print(platform.python_version())'))."
if [ ! -x "$PY" ]; then
  log INFO "Creating Python virtualenv in $VENV"
  python3 -m venv "$VENV" || die "Could not create the virtualenv. On Debian/Ubuntu the 'python3-venv' package may be missing."
fi
if [ ! -f "$VENV/.installed" ] || [ backend/requirements.txt -nt "$VENV/.installed" ]; then
  log INFO "Installing backend dependencies"
  run_logged pip "$PY" -m pip install --progress-bar off -r backend/requirements.txt || die "Installing backend dependencies failed (no internet?)."
  touch "$VENV/.installed"
fi

# ---- validate .env, prepare logging and the database (idempotent), read the settings ---------------------------------
PREFLIGHT_ERRORS="$(mktemp)"
if ! PREFLIGHT_OUTPUT="$(PYTHONPATH=backend "$PY" -m app.preflight 2>"$PREFLIGHT_ERRORS")"; then
  cat "$PREFLIGHT_ERRORS" >&2
  mkdir -p "$(dirname "$LAUNCH_LOG")"
  while IFS= read -r problem_line; do echo "$(date +%Y-%m-%dT%H:%M:%S%z) FATAL [start] $problem_line" >> "$LAUNCH_LOG" 2>/dev/null || true; done < "$PREFLIGHT_ERRORS"
  rm -f "$PREFLIGHT_ERRORS"
  die "Configuration or database check failed - fix .env as described above."
fi
cat "$PREFLIGHT_ERRORS" >&2
rm -f "$PREFLIGHT_ERRORS"
mapfile -t CONFIG <<< "$PREFLIGHT_OUTPUT"
APP_ENV="${CONFIG[0]}"
HOST="${CONFIG[1]}"; PORT="${CONFIG[2]}"
FRONTEND_HOST="${CONFIG[3]}"; FRONTEND_PORT="${CONFIG[4]}"
OLLAMA_URL="${CONFIG[5]}"; OLLAMA_MODEL="${CONFIG[6]}"
YOLO_ENABLED="${CONFIG[7]}"; NTFY_ENABLED="${CONFIG[8]}"; NTFY_LOCAL="${CONFIG[9]}"
NTFY_PORT="${CONFIG[10]}"; NTFY_URL="${CONFIG[11]}"; NTFY_PUBLIC="${CONFIG[12]}"
NTFY_IOS_RELAY="${CONFIG[13]}"
LAUNCH_LOG="${CONFIG[14]}/start.log"; LAUNCH_LOG_MAX_MB="${CONFIG[15]}"; LAUNCH_LOG_BACKUPS="${CONFIG[16]}"
FACE_RESTORE_ENABLED="${CONFIG[17]}"
rotate_launch_log
log INFO "Starting in $APP_ENV mode (backend port $PORT)"

if [ "$YOLO_ENABLED" = "1" ] && [ ! -f "$VENV/.yolo_installed" ]; then
  log INFO "Installing YOLO (PyTorch + Ultralytics), one-time download"
  TORCH_ARGS=()
  if ! { command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1; }; then
    TORCH_ARGS=(--index-url https://download.pytorch.org/whl/cpu)   # no usable GPU: small CPU-only build
  fi
  run_logged pip "$PY" -m pip install --progress-bar off torch torchvision "${TORCH_ARGS[@]}" || die "Installing PyTorch failed (no internet?). Set YOLO_ENABLED=false in .env to run without it."
  run_logged pip "$PY" -m pip install --progress-bar off ultralytics || die "Installing Ultralytics failed (no internet?). Set YOLO_ENABLED=false in .env to run without it."
  # ultralytics pulls the GUI OpenCV build; keep the headless one (no libGL needed on servers)
  run_logged pip "$PY" -m pip uninstall -y opencv-python || die "Removing the GUI OpenCV build failed."
  run_logged pip "$PY" -m pip install --progress-bar off --force-reinstall --no-deps "opencv-python-headless<5" || die "Installing headless OpenCV failed (no internet?)."
  touch "$VENV/.yolo_installed"
fi

port_in_use() {
  "$PY" - "$1" <<'EOF'
import socket, sys
s = socket.socket()
s.settimeout(1)
sys.exit(0 if s.connect_ex(("127.0.0.1", int(sys.argv[1]))) == 0 else 1)
EOF
}

if port_in_use "$PORT"; then
  die "Port $PORT is already in use by another process. Set PORT=<free port> in .env and re-run."
fi
if [ "$APP_ENV" = "development" ] && port_in_use "$FRONTEND_PORT"; then
  die "Frontend port $FRONTEND_PORT is already in use. Set FRONTEND_PORT=<free port> in .env and re-run."
fi

if [ "$FACE_RESTORE_ENABLED" = "1" ] && { [ ! -f "$VENV/.face_restoration_installed" ] || [ backend/requirements-face-restoration.txt -nt "$VENV/.face_restoration_installed" ]; }; then
  log INFO "Installing optional GFPGAN face-restoration dependencies"
  if ! "$PY" -c 'import torch, torchvision' >/dev/null 2>&1; then
    TORCH_ARGS=()
    if ! { command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1; }; then
      TORCH_ARGS=(--index-url https://download.pytorch.org/whl/cpu)
    fi
    run_logged pip "$PY" -m pip install --progress-bar off torch torchvision "${TORCH_ARGS[@]}" || die "Installing PyTorch for face restoration failed."
  fi
  run_logged pip "$PY" -m pip install --progress-bar off -r backend/requirements-face-restoration.txt || die "Installing GFPGAN dependencies failed."
  if "$PY" -m pip show opencv-python >/dev/null 2>&1; then
    log INFO "Keeping the server-safe headless OpenCV build"
    run_logged pip "$PY" -m pip uninstall -y opencv-python || die "Removing the GUI OpenCV build failed."
    run_logged pip "$PY" -m pip install --progress-bar off --force-reinstall --no-deps "opencv-python-headless<5" || die "Installing headless OpenCV failed."
  fi
  touch "$VENV/.face_restoration_installed"
fi

# ---- local ntfy server (private push notifications) ---------------------------------------------------------------
start_ntfy() {
  if [ "$NTFY_ENABLED" != "1" ] || [ "$NTFY_LOCAL" != "1" ]; then return 0; fi
  local health="http://127.0.0.1:$NTFY_PORT/v1/health"

  # Address phones use to reach this machine (auto-detected LAN IP unless NTFY_PUBLIC_URL is set).
  if [ -z "$NTFY_PUBLIC" ]; then
    local ip
    ip="$(ip -4 route get 1.1.1.1 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i=="src"){print $(i+1); exit}}' || true)"
    [ -n "$ip" ] || ip="$(hostname -I 2>/dev/null | awk '{print $1}' || true)"
    NTFY_PUBLIC="http://${ip:-127.0.0.1}:$NTFY_PORT"
  fi
  export NTFY_PUBLIC_URL="$NTFY_PUBLIC"

  if curl -fsS --max-time 2 "$health" 2>/dev/null | grep -q '"healthy": *true'; then
    log INFO "ntfy: already running on port $NTFY_PORT, reusing it (not managed by this script)"
    return 0
  fi
  if port_in_use "$NTFY_PORT"; then
    log WARN "ntfy: port $NTFY_PORT is used by another program. Set NTFY_PORT=<free port> in .env. Phone alerts via ntfy are unavailable."
    return 0
  fi

  local dir=tools/ntfy bin=tools/ntfy/ntfy
  if [ ! -x "$bin" ]; then
    local arch
    case "$(uname -m)" in
      x86_64|amd64) arch=amd64 ;;
      aarch64|arm64) arch=arm64 ;;
      armv7l) arch=armv7 ;;
      *) log WARN "ntfy: unsupported CPU $(uname -m); install ntfy yourself or set NTFY_LOCAL=false. Phone alerts via ntfy are unavailable."; return 0 ;;
    esac
    local name="ntfy_${NTFY_VERSION}_linux_${arch}.tar.gz"
    local base="https://github.com/binwiederhier/ntfy/releases/download/v${NTFY_VERSION}"
    log INFO "ntfy: downloading official release v$NTFY_VERSION (one time, into ./$dir)"
    mkdir -p "$dir"
    if ! { curl -fsSL --max-time 180 -o "$dir/$name" "$base/$name" && curl -fsSL --max-time 30 -o "$dir/checksums.txt" "$base/checksums.txt"; }; then
      log WARN "ntfy: download failed (no internet?). Phone alerts via ntfy are unavailable until it succeeds."
      rm -f "$dir/$name"; return 0
    fi
    if ! (cd "$dir" && grep " $name\$" checksums.txt | sha256sum -c --status -); then
      log WARN "ntfy: checksum mismatch, refusing to run the download."
      rm -f "$dir/$name"; return 0
    fi
    run_logged ntfy tar -xzf "$dir/$name" -C "$dir" --strip-components=1 --wildcards '*/ntfy' || { log WARN "ntfy: could not unpack the download. Phone alerts via ntfy are unavailable."; rm -f "$dir/$name"; return 0; }
    rm -f "$dir/$name"
  fi

  mkdir -p data/ntfy/attachments
  {
    echo "base-url: \"$NTFY_PUBLIC\""
    echo "listen-http: \":$NTFY_PORT\""
    echo "cache-file: \"$PWD/data/ntfy/cache.db\""
    echo "cache-duration: \"12h\""
    echo "attachment-cache-dir: \"$PWD/data/ntfy/attachments\""
    echo "attachment-file-size-limit: \"10M\""
    echo "attachment-expiry-duration: \"12h\""
    if [ "$NTFY_IOS_RELAY" = "1" ]; then echo "upstream-base-url: \"https://ntfy.sh\""; fi
  } > data/ntfy/server.yml

  "$bin" serve --config data/ntfy/server.yml >> data/ntfy/ntfy.log 2>&1 &
  NTFY_PID=$!
  for _ in $(seq 1 20); do
    if curl -fsS --max-time 1 "$health" >/dev/null 2>&1; then
      log INFO "ntfy: running. Phones subscribe via $NTFY_PUBLIC"
      return 0
    fi
    kill -0 "$NTFY_PID" 2>/dev/null || break
    sleep 0.5
  done
  log WARN "ntfy: failed to start, see data/ntfy/ntfy.log. Phone alerts via ntfy are unavailable."
  python3 backend/tools/lifecycle.py stop-child "$NTFY_PID" || log ERROR "Could not safely stop ntfy PID $NTFY_PID."
  wait "$NTFY_PID" 2>/dev/null || true
  NTFY_PID=""
}
start_ntfy

# ---- Ollama reachability (informational: the app starts either way) -------------------------------------------------
log INFO "Checking Ollama at $OLLAMA_URL (model: $OLLAMA_MODEL)"
if OLLAMA_TAGS=$(curl -fsS --max-time 4 "${OLLAMA_URL%/}/api/tags" 2>/dev/null); then
  if ! printf '%s' "$OLLAMA_TAGS" | "$PY" -c 'import json,sys; names={m["name"] for m in json.load(sys.stdin)["models"]}; want=sys.argv[1]; sys.exit(0 if want in names or (":" not in want and want+":latest" in names) else 1)' "$OLLAMA_MODEL"; then
    log WARN "Model '$OLLAMA_MODEL' is not installed on that Ollama server. Install it there with: ollama pull $OLLAMA_MODEL"
  else
    log INFO "Ollama model is available."
  fi
else
  log WARN "Cannot reach Ollama at $OLLAMA_URL - the app will start, but analysis/chat will fail until it is reachable."
fi

# ---- frontend ---------------------------------------------------------------------------------------------------
NODE_VERSION=20.19.1   # pinned; the download is verified against the official checksums

node_is_usable() {
  command -v node >/dev/null && command -v npm >/dev/null \
    && [ "$(node -p 'process.versions.node.split(".")[0]' 2>/dev/null)" -ge 18 ] 2>/dev/null
}

install_local_node() {
  local arch
  case "$(uname -m)" in
    x86_64|amd64) arch=x64 ;;
    aarch64|arm64) arch=arm64 ;;
    armv7l) arch=armv7l ;;
    *) log WARN "Unsupported CPU $(uname -m) for the automatic Node.js download."; return 1 ;;
  esac
  local name="node-v${NODE_VERSION}-linux-${arch}.tar.gz"
  local base="https://nodejs.org/dist/v${NODE_VERSION}" download=tools/.node_download
  log INFO "Node.js 18+ not found: downloading official Node.js v$NODE_VERSION into ./tools/node (nothing system-wide is changed)"
  mkdir -p "$download"
  if ! { curl -fsSL --max-time 300 -o "$download/$name" "$base/$name" && curl -fsSL --max-time 30 -o "$download/SHASUMS256.txt" "$base/SHASUMS256.txt"; }; then
    log WARN "Node.js download failed (no internet?)."
    rm -rf "$download"; return 1
  fi
  if ! (cd "$download" && grep " $name\$" SHASUMS256.txt | sha256sum -c --status -); then
    log WARN "Node.js checksum mismatch, refusing to use the download."
    rm -rf "$download"; return 1
  fi
  rm -rf tools/node
  mkdir -p tools/node
  tar -xzf "$download/$name" -C tools/node --strip-components=1
  rm -rf "$download"
}

frontend_needs_build() {
  [ "$APP_ENV" != "development" ] || return 1
  [ ! -d frontend/dist ] && return 0
  [ -n "$(find frontend/src frontend/index.html frontend/package.json -newer frontend/dist/index.html -print -quit 2>/dev/null)" ]
}

if ! node_is_usable && [ -x tools/node/bin/node ]; then PATH="$PWD/tools/node/bin:$PATH"; fi
if ! node_is_usable && { [ "$APP_ENV" = "development" ] || frontend_needs_build; }; then
  if install_local_node; then PATH="$PWD/tools/node/bin:$PATH"; fi
fi

if ! node_is_usable; then
  if [ "$APP_ENV" = "development" ]; then die "Node.js 18+ and npm are required for APP_ENV=development."; fi
  if [ ! -d frontend/dist ]; then die "Node.js 18+ and npm are required to build the UI."; fi
  log WARN "Node.js 18+ is unavailable; serving the existing UI build without rebuilding it."
else
  if [ ! -d frontend/node_modules ]; then
    log INFO "Installing frontend dependencies"
    run_logged npm npm --prefix frontend install --no-audit --no-fund || die "Installing frontend dependencies failed (no internet?)."
  fi
  if frontend_needs_build; then
    log INFO "Building the UI"
    run_logged vite npm --prefix frontend run build || die "Building the UI failed; see the output above."
  fi
fi

# ---- launch -----------------------------------------------------------------------------------------------------
if [ "$APP_ENV" = "development" ]; then
  log INFO "Development mode: UI on http://localhost:$FRONTEND_PORT  API on http://localhost:$PORT"
  (cd frontend && BACKEND_URL="http://127.0.0.1:$PORT" exec node node_modules/vite/bin/vite.js --host "$FRONTEND_HOST" --port "$FRONTEND_PORT" --strictPort) \
    > >(while IFS= read -r output_line; do emit INFO vite "$output_line"; done) 2>&1 &
  VITE_PID=$!
  (cd backend && exec "$PY" -m uvicorn app.main:app --host "$HOST" --port "$PORT" --reload) &
else
  log INFO "Open http://localhost:$PORT"
  (cd backend && exec "$PY" -m uvicorn app.main:app --host "$HOST" --port "$PORT") &
fi
BACKEND_PID=$!
if [ "$APP_ENV" = "development" ]; then
  wait -n "$BACKEND_PID" "$VITE_PID"
else
  wait "$BACKEND_PID"
fi
