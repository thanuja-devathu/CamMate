# CamMate: System and User Guide

This guide explains how to start CamMate, connect a camera or video, ask questions, create monitoring rules, receive alerts, and understand how the system processes frames.

> **About the screenshots:** These are screenshots of the CamMate interface using an isolated, simulated source and example responses. The figures, detection boxes, rules, alerts, and chat answer are illustrative; they are not results from an actual camera or model.

## 1. What CamMate does

CamMate watches **one active source at a time**: an IP-camera stream, a webcam attached to the server, or an uploaded video. It shows the feed in a React dashboard while the FastAPI backend coordinates detection, visual analysis, face matching, rules, and alerts.

For example:

1. Connect a camera or upload a video.
2. Create a rule such as **“Alert me when more than 5 people are visible.”**
3. Choose how to receive an alert.
4. The system analyzes selected frames and shows alerts when the rule's conditions are met.
5. Ask the chat questions about the current frame or selected frames from an uploaded video.

CamMate samples frames rather than understanding every moment of the video. Results are estimates and events may be missed. Do not rely on it as the sole safety, security, or identity-verification system.

## 2. Start the application

### Requirements

- Python 3.10 or later, `curl`, and a Bash-compatible environment.
- An Ollama server reachable from CamMate and a vision-capable model installed on it.
- Node.js 18 or later for the frontend build. The startup script can download a local Node.js runtime if necessary.
- First-run network access for dependencies and model assets that are not already cached.
- A source accessible **from the machine running the backend**, not only from the browser.

On the machine running Ollama, install the monitoring and fast-chat model:

```bash
ollama pull qwen3-vl:8b
```

For the optional detailed-chat button, also install:

```bash
ollama pull qwen3-vl:32b
```

From the project directory, create a configuration file if you do not already have one:

```bash
cp -n .env.example .env
```

Set `OLLAMA_URL` and, if needed, `OLLAMA_MODEL` in `.env`. Keep this file private: it may contain a bot token, server token, or other sensitive settings. Then run:

```bash
bash start.sh
```

The script prepares project-local dependencies and data, checks configuration, builds the frontend, and starts the application. When configured, it also starts its own local ntfy server. It does not need `sudo`. Read its output for errors and the actual address.

In the example production configuration, open **http://localhost:8765** on the server machine. If `PORT` differs in your `.env`, use that port instead. In development mode the frontend and backend use separate configured ports. Do not start another copy on an occupied port or stop unrelated services.

To check the backend, open `/api/health` on the configured backend address. Ollama must be reachable and the selected model available for VLM analysis to work. A configuration change generally requires a restart of CamMate to take effect; do not assume that editing `.env` changes an already-running process.

## 3. Get to know the dashboard

After signing in, reloading the same browser tab keeps your session. Signing out, closing the tab, or server-side session expiry requires signing in again. Passwords are not saved.

The sign-in page supports password managers, password visibility, and inline login errors. Setup commands and connection guidance are kept out of the sign-in interface. Operators should create the initial account with `bash start.sh setup-user` on the server and deploy behind HTTPS for production. A visual redesign does not encrypt an HTTP connection.

![Home dashboard with example feed, detector boxes and chat](screenshots/01-dashboard.png)

The top navigation has three pages:

- **Home:** source selection, live video, detected counts, recent alerts, and chat.
- **Rules:** create, edit, pause, resume, and delete watch rules.
- **Alerts:** view alert history, evidence, delivery status, and face-match reviews.

The top-right indicators summarize the server, detector, and visual-analysis status. The Home overview cards show recent alert counts, active rules, and the last alert.

Home, Rules, Alerts, chat, and dialogs share the sign-in page's visual style, with consistent rounded cards, spacing, typography, and light/dark colours. Light mode uses a tinted workspace, stronger outlines, and elevated white cards so panel boundaries stay visible. The feed/chat layout, navigation, rule evaluation, alert controls, and available workflows are unchanged. On narrow screens, controls and details wrap or stack to stay readable; keyboard focus remains visible and reduced-motion preferences are respected.

The Rules and Alerts panels fill the available page height even when empty or showing only a few items. Empty-state messages are centered in the remaining space; populated lists keep normal row heights and scroll when needed.

The chat's **Analyse** selector has a separate label and spacing above the message composer. Its styled dropdown retains standard keyboard controls and the existing latest-feed/previous-frame options.

On Home, the source controls are above the video. The **Detection boxes** switch overlays recent YOLO detections on the displayed feed. These boxes can lag behind a moving frame; they are not a guarantee of correct detection. **People now** is a detector estimate, and the object chips count supported YOLO labels, not every possible object. The processing preview appears automatically while a source is active or sampled work remains; there is no processing-frame toggle. Its information strip shows only capture time (IST), video position, frame ID, and pending/processing counts. The latest scene description appears above a separate row of saved YOLO/face details. The technical frame-to-alert flow chart is not displayed. The Alerts page shows only the main rule-alert list; the separate **Recorded alerts** and **Recorded activity** panels are not displayed. The separate historical-chat panel is also not displayed; the main feed chat remains available. Stored operational alerts and observations are not deleted, and the history APIs remain available.

## 4. Connect a video source

### Option A: IP camera or network stream

1. On **Home**, select **Stream URL**.
2. Enter the complete stream address supplied by the camera or streaming server.
3. Select **Connect** and wait for the feed.

Examples of URL shapes:

```text
rtsp://USERNAME:PASSWORD@CAMERA_IP:554/STREAM_PATH
http://CAMERA_IP:PORT/VIDEO_PATH
```

Replace the placeholders with the actual address and stream path provided by your camera. RTSP is a common protocol for network-camera video; CamMate requests RTSP over TCP. An ordinary camera administration page is not necessarily a video-stream URL.

The backend machine must be able to reach the camera, and the camera account must have permission to view the stream. Never publish real usernames, passwords, private IP addresses, or stream URLs in screenshots or shared documents.

### Option B: Server-connected webcam

1. Select **Webcam**.
2. Enter the camera device index, normally starting with `0`.
3. Select **Connect**.

The webcam must be connected to the machine running the backend. This is not a browser-based camera picker for a remote user's laptop or phone.

### Option C: Uploaded video

![Upload video controls](screenshots/03-upload.png)

1. Select **Upload**.
2. Select **Choose video…** and choose a supported video file.
3. Select **Upload & analyse**.
4. The file is decoded and plays in the feed. A progress indicator shows its position.

Common accepted formats include MP4, AVI, MOV, MKV, and WebM, provided OpenCV can decode the file's codec. The default upload limit is 2048 MB and can be configured with `MAX_UPLOAD_MB`. Uploaded playback stops at the end by default. The file picker resets at completion; the processing preview remains until queued analysis finishes, then the video panel returns to the empty "No video source connected" state. Stored alerts and historical analysis are not deleted. Set `CAMMATE_VIDEO_END_BEHAVIOR=loop` before starting the backend to loop; each pass uses a new tracking session. Analysis samples the playback; uploading a file does not automatically analyze every frame.

Use **Disconnect** to stop using the current source, or connect another source to replace it. Replacing a source changes the feed for the application, not just for one browser tab.

## 5. Show the frame being analyzed

![Live feed beside an example VLM analysis frame](screenshots/02-processing-frame.png)

Enable **Processing frame** above the video to split the panel:

- **Live feed:** the current playback or camera view, optionally with recent YOLO boxes.
- **Processing / Last analysis:** the full-frame JPEG sent to the monitoring VLM for the current or most recent visual-rule analysis. It may be older than the live feed.
- **Captured:** the frame's capture time and, for an uploaded file, the video position.
- **VLM sample interval:** the configured sampling interval.
- **Waiting:** the number of frames waiting for VLM processing.
- **Dropped:** waiting samples replaced by newer ones because processing was behind.

If there is no image, connect a source and enable a rule that requires VLM analysis. A YOLO-only count rule or a face-only rule does not necessarily produce a VLM frame. The full-frame panel does not show additional person crops or image tiles that some rules may also send to the model.

## 6. Ask questions about the feed

![Chat with illustrative question, evidence frame and answer](screenshots/04-chat.png)

1. Connect a source.
2. In **Ask about the feed**, type a question or select a suggested question.
3. Select **Send**.
4. Review the answer **and its analysis frame**. Select the frame thumbnail to enlarge it.

Example questions:

```text
What is happening here?
How many people are there?
Describe what is visible near the door.
```

The ordinary question freezes a frame when the request reaches the server. Playback can move on while the answer is being generated. The default fast chat uses `qwen3-vl:8b`. **Give more detailed answer** asks `qwen3-vl:32b` about the same evidence; that model must be installed on Ollama.

After an answer, the **Analyse** selector lets you use the **Latest feed (new capture)** or **Previous analysis frames** for a follow-up. Previous evidence is temporary and can expire or be lost on server restart.

For an **uploaded video**, you can also ask about a time or range, for example:

```text
What is visible at 00:30?
What is visible between 00:10 and 00:20?
Describe the whole video.
```

The system selects up to six frames for a range or whole-video request; it does not inspect every frame. Time and whole-video requests are for uploaded files, not a live stream's historical recording. Do not add people counts across sampled frames as if they were unique people.

## 7. Create a watch rule

![Rules page with example count and visual rules](screenshots/05-rules.png)

1. Open **Rules** and select **New rule**.
2. In **What should be watched?**, describe one visible condition in plain language. Example:

   ```text
   Alert me when more than 5 people are visible
   ```

3. Check the preview: it indicates whether the rule uses a detector count, the vision model, or an unsupported condition.
4. Optionally upload a reference image if the rule needs a particular person or object.
5. Choose at least one alert method: **Dashboard alarm**, **Telegram**, or **ntfy push**. Telegram and ntfy require their respective setup.
6. Under **Repeat alerts**, choose the cooldown.
7. Select **Create rule**.

![Creating an example detector-count rule](screenshots/06-create-rule.png)

The new rule appears on the Rules page. Its evaluation badge, alert channels, cooldown, and last-check reason are shown in the row. Use the switch to pause or resume it, the pencil to edit it, or the trash icon twice to confirm deletion. Editing or pausing a rule affects the shared system.

### Examples and evaluation paths

| Example instruction | Main evaluation path |
|---|---|
| `Alert me when more than 5 people are visible` | YOLO count, while fresh supported detections are available. |
| `A helmet is visible` | VLM visual rule; depending on classification, enlarged image tiles may also be checked. |
| `A person is holding a gun` | VLM full frame and, when needed and people are detected, enlarged person crops. |
| `A weapon is visible` | VLM full frame and, when needed, overlapping frame tiles. |
| `Alert me when a person wearing a red hoodie is visible` | VLM clothing detail; enlarged frame tiles can help inspect the garment. |
| `Alert me when someone has a hand raised` | VLM visible-pose condition, not a claim about movement or intent. |
| A supported person-reference rule with a usable face photo | YuNet face detection and SFace face comparison. |
| An object-reference image with an appearance instruction | VLM comparison against the reference and the current frame. |

These are examples, not guarantees. YOLO11n does **not** have a gun class. A VLM may miss or misidentify an object, especially when it is small, obscured, or blurry. When a detector count is unavailable, an applicable count rule can fall back to a VLM estimate.

Use `scripts/make_sample_video.py` to generate a sample clip for trying the red-hoodie and raised-hand rules. Alerts need a confirmed condition (default two positive checks) and respect the 120-second cooldown, so brief gestures may not alarm; actual alert delay depends on playback rate and queue depth.

A bare numeric count means **exactly** that number: `2 males`, `2 male persons`, or `2 people` requires a count of two, not three or more. Explicit comparisons retain their meaning: `at least 2 males` means two or more, and `more than 2 males` means three or more. Male/female counts are estimates of visible presentation, not verified sex or gender identity; the application compares the estimated count with the rule rather than accepting the model's interpretation of the threshold.

Rules that require motion or a history of time, such as **“a person entered”** or **“someone is running,”** cannot reliably be established from one still frame and may be marked unsupported. Prefer a visible-state rule such as **“a person is visible near the door.”** The preview is the authoritative indication for the entered wording.

### Cooldown and confirmations

**Repeat alerts** is the minimum quiet period after the same rule fires; it is not the frame sampling interval. A two-minute cooldown prevents repeated alerts from that rule for two minutes, even if the condition remains visible.

Simple YOLO count rules also use `INSTANT_HOLD_SECONDS` (default: two seconds) before firing. VLM and face rules can require consecutive positive checks through `RULE_CONFIRMATIONS` and `FACE_CONFIRMATIONS`. Higher confirmation counts can reduce false alerts but can delay or miss short events.

## 8. Use a reference image for a person

1. Open **Rules → New rule**.
2. Under **Reference image**, select **Upload a photo** and choose a clear image of one person with a visible face.
3. Wait for the photo check. Follow the displayed guidance if the image has no usable face, multiple faces, or a face that is too small.
4. Use a simple presence instruction, such as **“Alert if this person is visible.”**
5. Select the alert channels, set the cooldown, and create the rule.

YuNet locates faces, and SFace compares embeddings from the reference and camera frame. Similarity is a score, **not a probability or proof of identity**. The Alerts page can show a **face match** or a **possible match** for review. Review the original camera crop alongside the reference before deciding.

If enabled and available, GFPGAN may enhance a small face to suggest a possible match. Enhancement can change appearance; an enhancement-only result is for human review and cannot by itself establish a strong match. Image quality, camera angle, lighting, occlusion, and thresholds all affect results.

## 9. Set up alert delivery

![Alert delivery options in the rule form](screenshots/07-alert-options.png)

### Dashboard alarm

Turn on **Dashboard alarm** when creating the rule. A triggered alert can show a banner and sound a siren in an open dashboard. Browser audio may require a user interaction and suitable sound settings. Use **Silence alarm** on the banner to stop the sound.

### ntfy phone notifications

1. In the rule form, enable **ntfy push (only me)**.
2. Select **Set up ntfy**.
3. Install the ntfy app on the phone.
4. In the app, add the displayed server and subscribe to the displayed private topic, or use the provided app link.
5. Select **Send test notification** and confirm it arrives on the phone.
6. Keep ntfy selected and finish creating the rule.

The default startup configuration can run a local ntfy server as a process started by `start.sh`. The phone must be able to reach the displayed server, typically on the same network or through a VPN. Phone OS settings and, for iOS, the configured relay can affect delivery. A successful server-side send alone does not guarantee phone delivery.

The topic acts like a secret: anyone who knows it and can access the server may be able to read notifications. Do not include real topics or server tokens in screenshots. Disconnecting a destination can pause rules that depend on it.

### Telegram messages

1. Create a Telegram bot through **@BotFather** and obtain its token.
2. Set `TELEGRAM_BOT_TOKEN` in the private `.env` file and restart CamMate.
3. In the rule form, enable **Telegram (only me)** and select **Connect Telegram**.
4. Open the bot link and press **Start** in Telegram.
5. Wait for the dashboard to show the paired account, then create the rule with Telegram enabled.

Do not share the bot token. Telegram delivery requires the server to reach Telegram and the recipient to complete pairing.

The implemented alert channels are dashboard alarm, Telegram, and ntfy. Email/SMTP delivery is not currently offered in the rule form.

## 10. Review and manage alerts

![Alerts page with an illustrative alert and delivery status](screenshots/08-alerts.png)

Open **Alerts** to see alert messages, timestamps, snapshots when available, and channel delivery results. Select a snapshot to enlarge it. Selecting an individual recent alert or the alarm banner's **View** opens that alert directly on the Alerts page. **Back to alerts**, closing the detail, or browser Back returns to the Alerts list. A snapshot can be absent, for example for a manual alert or if saving the image failed.

The alert list, recent alerts, and alarm banner show the alert title and frame summary without repeating capture, rule, or processing details. Existing delivery indicators and action buttons remain available. The detail dialog places the snapshot on the left and the frame summary, rule, capture time, analysis delay, and alert time on the right; smaller screens stack the image above the details. Times show India Standard Time first, labelled `(IST)`, with UTC underneath, regardless of the browser's timezone. Capture time is when CamMate sampled the frame, not a timestamp printed inside the video. Missing capture or delay data is shown as **Not recorded**, rather than substituting the alert creation time.

For a possible face match, compare the **Reference** and **Original camera crop**; use **Same person** or **Not the same** when a review is offered. An enhanced crop is an additional suggestion, not original evidence.

- **Test alarm** creates a manual dashboard alarm; it does not test a rule, VLM, face matcher, Telegram, or ntfy delivery.
- **Delete alert** removes an individual alert after confirmation.
- **Clear all** removes the alert history. Use it only when you intend to delete that shared history.
- Delivery badges show whether each configured channel succeeded, failed, or was skipped; inspect the details when troubleshooting.

## 11. How the system works internally

```mermaid
flowchart LR
    S["Camera / webcam / uploaded video"] --> C["OpenCV capture"]
    C --> F["Live dashboard feed"]
    C --> Y["YOLO11n: boxes and counts"]
    C --> Q["Bounded frame sampling queue"]
    C --> U["YuNet + SFace: face reference rules"]
    Q --> V["Ollama Qwen3-VL: visual rules"]
    Y --> F
    Y --> R["Rule engine"]
    Y --> V
    V --> R
    U --> R
    R --> A["PostgreSQL event + optional snapshot"]
    A --> N["Dashboard / Telegram / ntfy"]
    C --> CH["Chat frame selection"]
    CH --> O["Ollama Qwen3-VL: chat"]
    O --> UI["Chat answer + evidence"]
```

| Component | Role |
|---|---|
| React + Vite | Dashboard, rule form, alert history, chat, and source controls. |
| FastAPI | API, WebSocket events, coordination, and frontend serving in production mode. |
| OpenCV / FFmpeg | Decode live streams, webcams, and uploaded files. |
| YOLO (`YOLO_MODEL`) | Supported-object detections, boxes, and counts. The default is YOLO11n; the accuracy-focused demo uses YOLO11x. |
| Qwen3-VL through Ollama | Visual rules and image questions; monitoring uses `OLLAMA_MODEL`, normally `qwen3-vl:8b`. |
| YuNet + SFace | Detect and compare faces for reference-person rules. |
| GFPGAN | Optional enhancement-assisted face suggestions for review. |
| PostgreSQL + local files | Store rules, alert records, references, uploads, snapshots, and model assets. |
| ntfy / Telegram | Optional push and messaging integrations. |

Capture, YOLO inference, and face inference run independently. A single detector worker handles latest live frames and saved sample requests; ByteTrack consumes live detections. A single CPU executor handles reference-photo and enrolled-profile face inference. Five asynchronous Ollama workers send requests without waiting for YOLO or face results. A separate coordinator joins durable component results by frame ID and applies sampled rules in capture order. Parallel dispatch does not guarantee a speedup when model or hardware capacity is saturated.

## 12. Sampling, resolution, and configuration

Edit `.env` on the backend machine; [.env.example](../.env.example) lists the available settings. Restart CamMate for changes to take effect.

| Setting | Meaning |
|---|---|
| `OLLAMA_URL`, `OLLAMA_MODEL` | Ollama server and monitoring VLM. |
| `MONITOR_SAMPLE_FPS=1` | Camera sampling rate for visual-rule analysis. Each sampled JPEG is persisted until analysis completes. |
| `MONITOR_ANALYSIS_WORKERS=5` | Dedicated concurrent Ollama request workers; limited to five. YOLO and face workers are additional. |
| `FRAME_CONTEXT_INTERVAL_MINUTES=5` | Refresh interval for the text-model summary of the last hour of completed frame analyses. |
| `FRAME_ANALYSIS_RETENTION_HOURS=24` | How long completed per-frame results are retained; queued frames are not pruned. |
| `MONITOR_INTERVAL`, `MONITOR_MAX_IDLE`, `MOTION_THRESHOLD` | Legacy direct-monitor settings; the durable sampled-frame pipeline does not skip queued frames based on scene motion. |
| `YOLO_MODEL`, `YOLO_FPS`, `YOLO_CONF` | Detector weights, target checks per second, and confidence threshold. |
| `YOLO_THREADS=1`, `YOLO_IMGSZ` | One PyTorch CPU inference thread; detector input defaults to 480px. The accuracy-focused demo uses 960px. The thread cap is reapplied after Ultralytics backend setup, before warmup/inference. |
| `FACE_MIN_SIZE` | Minimum comparable reference face width. Correlated face checks use the persisted `MONITOR_SAMPLE_FPS` samples; `FACE_FPS` and `CAMMATE_ENROLLED_FACE_FPS` do not create extra inference loops in this pipeline. |
| `FACE_MATCH_THRESHOLD`, `FACE_POSSIBLE_THRESHOLD` | Similarity thresholds for strong and possible matches. Calibrate for your own camera. |
| `RULE_CONFIRMATIONS`, `FACE_CONFIRMATIONS` | Positive checks required for VLM and face rules. |
| `INSTANT_HOLD_SECONDS` | Hold period for simple YOLO count conditions. |
| `FRAME_MAX_SIDE`, `CHAT_FRAME_MAX_SIDE` | Maximum longest side of monitoring VLM and chat JPEGs. Defaults are 768 and 1280 pixels respectively. Durable samples retain source resolution for face analysis. |
| `CAMMATE_POSTGRES_ADMIN_DSN`, `DATA_DIR` | PostgreSQL server CamMate creates its own database on, and the runtime data location. |
| `TELEGRAM_BOT_TOKEN`, `NTFY_*` | Optional notification settings. Keep secrets private. |

The example configuration samples one frame per second and starts five analysis workers. Ollama throughput may be lower than the sampling rate, so pending work can accumulate; the dashboard reports queue depth and oldest pending frame. A pending frame is stored in the PostgreSQL database and retained for retry after model errors or an application restart. Its JPEG is released after a terminal analysis record is saved. The structured observations remain available to the rolling one-hour context and chat.

Each sampled frame has a stable PostgreSQL job ID and source-session key, with separate required `yolo`, `face`, and `ollama` result flags. A component failure retries only that component with exponential backoff (up to 60 seconds); successful component results survive retries and restarts. Workers return immediately after saving results, rather than waiting for earlier frames. The coordinator waits for every required result before applying visual/face rules and producing the merged summary. A persistent failure can delay later sampled alerts, but cannot consume all five Ollama workers waiting for capture order. The preview shows the earliest dispatched frame; detailed component readiness is available in the monitor API rather than the preview's information strip.

Delayed frames use the current enabled rules when processed. Rule edits invalidate only rule-dependent face/Ollama results; frame-specific YOLO results can be reused. Confirmation state is scoped to the source session and rule definition, and persisted; replaying a joined frame cannot create a second legacy alert. Alerts include capture time and processing delay. Reference-photo strong/possible-match review and enhancement-only suggestions are preserved; reference uploads are never automatically enrolled in face profiles. When enrolled-face recognition uses YuNet/SFace, both workflows share that backend and one inference executor. Enrolled-face events consume saved inference at the join, and semantic weapon events reuse the common scene response (including its actual model metadata), without an additional VLM call. `CAMMATE_WEAPON_VLM_MODEL` does not select a separate model in this shared path.

Five workers allow concurrent requests, but do not guarantee five times the throughput; Ollama and GPU capacity remain the bottleneck. If analysis is slower than capture, database storage grows until the backlog drains. Monitor disk space. All sampled upload frames continue processing after EOF; only the high-rate live YOLO path skips superseded frames. YOLO count alerts use their independent live hold/cooldown loop and do not wait for sampled Ollama/face joins. Ollama's finite, configurable `OLLAMA_TIMEOUT` bounds individual requests; timeout/invalid-response errors remain visible and retry. Changing the architecture does not by itself remove a throughput backlog.

With no enabled visual rules (including face-only monitoring), the VLM still describes the scene using a scene-only prompt and an explicitly empty rule-result array. It must not invent rule IDs. Invalid responses remain errors and retry; scene analysis does not create a custom-rule alert when no rules are configured.

The demo now prioritizes count accuracy over detector FPS with `YOLO_MODEL=yolo11x.pt`, `YOLO_IMGSZ=960`, `YOLO_CONF=0.35` and one CPU thread. In the reported eight-person crowd snapshot, YOLO11n at 640px counted six: two occluded detections fell below the confidence cutoff. Lowering the cutoff recovered those people but introduced extra/duplicate detections in other tested video frames. YOLO11x at 960px counted eight in that snapshot and several neighboring crowd frames without lowering the cutoff. It still missed people in some frames; neither a larger model nor higher resolution guarantees exact counts.

The tested YOLO11x/960px inference took approximately 1.6 seconds per frame on this CPU, versus approximately 0.77 seconds at 640px and 3 seconds at 1280px. These are host-specific measurements. `YOLO_FPS=24` remains a target, not achieved throughput: this accuracy-focused configuration cannot sustain 20–30 detector FPS on the tested CPU. Live detection skips superseded frames, while durable samples are retained, so sampled analysis queues can grow and alerts can be delayed. Detector status exposes `cpu_threads`, actual live/total processed FPS, and skipped live frames. Configuration changes require a subsequent operator-controlled CamMate restart; existing services are not automatically restarted and saved detections/alerts are not retroactively corrected.

Durable samples retain source resolution so the VLM image limit cannot shrink faces below the face worker's minimum size. This uses more queue storage; existing downscaled queued JPEGs cannot recover lost detail. Only the monitoring VLM image is downscaled when its longest side exceeds the configured maximum, preserving aspect ratio. For example, a 1280 × 720 sample is sent to the VLM as 768 × 432 with the default monitoring limit. Smaller frames are not enlarged by this step. Some visual rules also use separately prepared person crops or frame tiles. `FACE_MIN_SIZE` measures face width in the saved frame; a 48-pixel minimum excludes a 40-pixel-wide face even at original resolution. The demo uses 32 pixels, matching `CAMMATE_ENROLLED_FACE_MIN_SIZE`, without lowering similarity thresholds or confirmation requirements.

## Data and history

CamMate stores rules, alerts, queued frames, analyses, tracking and history in one PostgreSQL database that it creates for itself on first start (see [startup and uninstall](START_SCRIPT.md)). History starts empty; nothing is imported from earlier installations. Set `CAMMATE_ACTIVATION_TIME` (UTC) to exclude history before a chosen instant; it defaults to 2000-01-01 so all history is in scope. Uploads, snapshots, reference photos and model weights stay in `DATA_DIR`.

## 13. Troubleshooting and safety

| Problem | Check |
|---|---|
| Dashboard offline | Confirm the backend is running and you opened the configured address and port. |
| Camera will not connect | Verify the actual stream URL, credentials, network reachability, and camera availability from the backend machine. |
| Webcam unavailable | Check that it is attached to the backend host and try the correct device index. |
| Detector shows loading or error | Check model availability and backend logs; first-time weights may require network access. |
| No processing frame | Enable a VLM-based visual rule, connect a source, and wait; count-only and face-only rules use different paths. |
| Chat or visual rules fail | Check `/api/health`, Ollama reachability, and whether the required vision model is installed. |
| No alert | Check the rule is enabled, preview/evaluation reason, source quality, thresholds, confirmations, hold time, and cooldown. An event may also have been missed. |
| Phone receives nothing | Check the displayed ntfy server/topic, phone connectivity and notification settings; use the ntfy test button. |
| Telegram unavailable | Check the bot token, restart after configuration, and complete pairing by pressing **Start** in the bot. |
| Old settings still visible | Restart the application after editing `.env`, and confirm no environment variable overrides it. |

Startup and backend logs are normally under `logs/`. Avoid sharing logs, screenshots, camera credentials, reference photos, snapshots, ntfy topics, or bot tokens without checking their contents.

The dashboard and API do not implement user authentication. Keep them on a trusted network; do not expose them directly to the public internet. If Ollama is remote, images sent for analysis leave the CamMate machine for that configured server. Obtain appropriate consent and follow applicable privacy rules when monitoring people.
