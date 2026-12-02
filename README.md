# CamMate

CamMate is a camera-monitoring application that analyzes sampled video frames, answers questions about visible scenes, and raises alerts for user-defined conditions.

## Project Description

Watching a camera feed continuously requires an operator to notice relevant events and decide when to act. A fixed object detector can count supported objects, but it cannot explain a scene or evaluate every condition an operator might describe. CamMate combines object detection with vision-language analysis so operators can inspect a feed, ask questions, and configure monitoring rules in one dashboard.

After signing in, the user connects a stream or webcam, or uploads a video. The React interface shows the feed, processing frame, and chat. FastAPI captures frames, coordinates analysis, evaluates rules, and saves triggered alerts with available snapshots. Rules can use detector counts, visible conditions such as a red hoodie or raised hand, or reference images. Confirmation checks and per-rule cooldowns control repeated alerts.

The application monitors **one active source at a time**. Analysis uses sampled images; counts and descriptions are estimates. Slow inference can delay alerts and grow the database-backed queue. Brief or obscured events can be missed. Human review remains necessary.

### Key Features

- **Video inputs:** RTSP/HTTP streams, server-attached webcams, and uploaded videos; RTSP capture uses TCP.
- **Monitoring view:** live detection boxes, supported-object counts, automatic processing-frame preview, queue counts, and scene descriptions.
- **Frame-grounded chat:** streamed answers with the exact analysis images, uploaded-video timestamp/range questions, and follow-ups using cached frames.
- **Watch rules:** create, edit, pause, or delete plain-language conditions; supported count rules distinguish comparisons such as exactly, at least, and more than.
- **Reference-image rules:** visual reference comparisons and optional YuNet/SFace face matching, with human review for possible face matches.
- **Alerts:** saved rule alerts, snapshot details, capture and alert times in IST and UTC, dashboard alarms, and optional Telegram or ntfy delivery.
- **One command, one config file:** `bash start.sh start | stop | status | setup-user | uninstall`, configured entirely by `.env`.

**Built with:** React 18, Vite 5, Python, FastAPI, OpenCV, Ultralytics YOLO, PostgreSQL, and Ollama.

<!-- ## Demo

[TO BE PROVIDED: dashboard demo recording or public video link]

The recording should show login, a video source, rule creation, an alert, and chat with captured-frame evidence. No dashboard recording was supplied; the images in [docs/screenshots/](docs/screenshots/) show the dashboard pages. -->

## System Architecture

![CamMate source capture, analysis workers, chat, persistence, and alert delivery](docs/images/architecture.svg)

FastAPI coordinates source capture, analysis, persistence, and browser communication. The dashboard receives video through MJPEG, chat through streamed responses, and alert updates through a WebSocket. Monitoring and chat select their own image evidence; a chat answer does not simply repeat the latest monitoring summary.

**Capture and durable work.** OpenCV decodes the active source. At the default `MONITOR_SAMPLE_FPS=1`, the sampler stores a native-resolution JPEG and capture metadata in PostgreSQL. Queued samples are retained until analysis completes, including across backend restarts; they are not replaced by the newest frame when inference falls behind.

**Independent analysis workers.** The pipeline runs one YOLO worker, one face worker, and up to five Ollama workers, with components used as required by the configuration and rules. Workers claim work with `FOR UPDATE SKIP LOCKED`, so concurrent workers never take the same item. Results are correlated by frame and joined in capture order. Supported live count rules also use a separate detector-driven hold check, without waiting for visual-language analysis.

**Models and rule evaluation.** YOLO supplies supported-object detections and count estimates. Ollama's configured vision model evaluates visual rules and describes scenes; reference-face checks use YuNet/SFace when enabled. Rule confirmations, cooldowns, and component retries are handled by the backend. Throughput depends on the models and hardware; no processing rate is guaranteed.

**Chat evidence.** Chat normally uses `qwen3-vl:8b`; **Give more detailed answer** uses `qwen3-vl:32b` on the same captured evidence. Previous-frame follow-ups use a short-lived server-side cache, not reconstructed historical video. New captures require a connected source, while cached-frame follow-ups can continue after disconnection until the cache expires.

**Storage and delivery.** CamMate keeps rules, sampled jobs, completed analyses, alerts and history in **one PostgreSQL database that it creates and owns** (`cammate_<random>`); it never modifies any other database. Uploads, references, and snapshots live under `DATA_DIR`. Only one instance can own a database at a time, and a restart requeues interrupted work. Dashboard alarms use browser audio and WebSocket events; Telegram and ntfy require their respective configuration. SMTP/email delivery is not implemented. When uploaded playback ends, pending analysis drains before the video panel returns to its empty state.

## Getting Started

### Prerequisites

- Linux with Bash, `curl`, and Git if cloning.
- Python **3.10+**, including `venv` and pip.
- Node.js **18+** and npm for the frontend build. The startup script can download a project-local Node runtime on supported Linux architectures.
- **PostgreSQL 16+** reachable from the backend, and a role with `CREATEDB`. CamMate creates its own database; it does not install, start or reconfigure PostgreSQL.
- A running Ollama server reachable from the backend. First-time setup needs network access for dependencies and model downloads; inference hardware must accommodate the selected models.
- A camera reachable from the backend, a webcam attached to that machine, or a supported video file.

### Setup

1. **Obtain the project.** Replace the repository placeholders with the actual location, or enter an existing checkout.

   ```bash
   git clone https://github.com/thanuja-devathu/CamMate.git
   cd https://github.com/thanuja-devathu/CamMate.git
   ```

2. **Edit the one configuration file.** `bash start.sh setup-user` creates `.env` from the template (owner-only, with a generated JWT secret). Or copy it yourself:

   ```bash
   umask 077 && cp -n .env.example .env
   ```

   In `.env`, set `CAMMATE_POSTGRES_ADMIN_DSN` to a PostgreSQL URL for a role that may create databases, `OLLAMA_URL` to your Ollama server, and `OLLAMA_MODEL=qwen3-vl:8b`. Set `HOST=127.0.0.1` for local-only access, choose a free `PORT` (default 8765), and keep `APP_ENV=production` so one server serves the API and built UI. Every other setting is optional.

3. **Create the administrator account.** Run this once in an interactive terminal; it prepares the Python environment if needed and stores only a password hash in `.env`.

   ```bash
   bash start.sh setup-user
   ```

   Keep `.env` private and out of version control. Login survives reloads in the same browser tab; tokens expire after one hour. Use HTTPS beyond a trusted local connection.

4. **Install Ollama models on the Ollama machine.** Use an existing Ollama service; the application does not install or start it.

   ```bash
   ollama pull qwen3-vl:8b
   ollama pull qwen3:8b
   # Optional: required only for the detailed-answer button
   ollama pull qwen3-vl:32b
   ```

   The vision model handles monitoring and fast chat. The text-only `qwen3:8b` model supplies background rolling frame-context summaries. Images are sent to the configured Ollama server, which may be remote.

5. **Start the complete application.**

   ```bash
   bash start.sh start
   ```

   The script validates settings, creates and migrates CamMate's PostgreSQL database, installs missing analysis/frontend dependencies, builds React, and starts FastAPI. It can also start a local ntfy server when enabled; set `NTFY_ENABLED=false` if push notifications are not needed. Telegram requires `TELEGRAM_BOT_TOKEN` and recipient pairing. Run without sudo, and choose another port rather than stopping an existing service.

6. **Open and verify.** With the default port, open [CamMate on localhost](http://localhost:8765), sign in as `admin`, and use **Stream URL**, **Webcam**, or **Upload** on Home.

   ```bash
   curl -fsS http://localhost:8765/api/health
   ```

   This returns a model-health JSON report; check `reachable`, `model_available`, and `vision`, not just the HTTP status. The startup log prints the application URL. If `PORT` differs, use that port in both the browser and health check. See the [System and User Guide](docs/USER_GUIDE.md) for rule and notification walkthroughs.

### Lifecycle

```bash
bash start.sh status       # is the launcher running?
bash start.sh stop         # stop it and the processes it started
bash start.sh setup-user   # change the administrator password
bash start.sh uninstall    # remove dependencies, data and CamMate's own database
```

`status` reports the launcher, not application health. `stop` controls only this checkout's registered launcher and its children. `uninstall` asks for confirmation and removes local dependencies and data; it drops only the PostgreSQL database CamMate created and verified as its own, never an existing one, and never changes Ollama or other shared services. See [Operations](docs/START_SCRIPT.md) for recovery and deletion details.

### Tests

```bash
cd backend && .venv/bin/python -m unittest discover -s tests -t .
node --test frontend/tests/*.test.js frontend/tests/*.test.mjs
```

Backend tests that need a database are skipped unless `CAMMATE_TEST_ADMIN_DSN` is set to a PostgreSQL URL whose role may create databases; they use one temporary, ownership-verified database that is dropped at exit.

## Repository Structure

```text
CamMate/
|-- backend/
|   |-- app/              # Capture, detector, rule pipeline, chat, and database access
|   |-- api/              # HTTP routers, including administrator login
|   |-- core/             # Authentication, PostgreSQL pool, ownership, migrations
|   |-- migrations/       # Checksummed PostgreSQL schema migrations
|   |-- services/         # Analysis services and rolling frame context
|   |-- tools/            # Launcher, database ownership and admin-setup helpers
|   |-- tests/            # Python tests
|   `-- requirements.txt  # Base backend dependencies
|-- frontend/
|   |-- src/              # React dashboard, components, and API client
|   `-- tests/            # Node-based frontend regression tests
|-- scripts/              # Sample-source utilities
|-- docs/                 # User guide, operations guide, screenshots and architecture image
|-- models/               # Face model manifest and files
|-- validation/           # Uninstall safety test
|-- .env.example          # The one configuration file's template; copy to private .env
`-- start.sh              # start | stop | status | setup-user | uninstall
```

The backend separates HTTP orchestration from source capture, model calls, rule evaluation, and persistence. Within [backend/app/](backend/app/), `main.py` wires the application together, `video.py` reads sources, `frame_pipeline.py` coordinates durable component work, and `db.py` fronts the PostgreSQL stores. The chat frame-selection and analysis modules provide evidence independently of monitoring.

The [frontend](frontend/src/) contains dashboard pages, dialogs, chat, and the authenticated API client. The [backend tests](backend/tests/) and [frontend tests](frontend/tests/) cover processing, rule semantics, media access, chat evidence, and presentation. The [scripts](scripts/) generate sample sources; [docs](docs/) contains longer walkthroughs.
