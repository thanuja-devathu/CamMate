# CamMate

CamMate is a camera-monitoring application that combines live video, object detection, vision-language analysis, and configurable alerts.

## Project Description

Camera operators may need to watch several feeds and recognize events that a fixed object detector cannot describe. CamMate provides a dashboard for connecting an IP-camera stream or webcam, or uploading a video, then reviewing frames and defining plain-language monitoring rules. The system analyzes sampled images; it does not continuously understand every frame or guarantee that an event will be detected.

The React dashboard sends source and rule requests to a FastAPI backend. OpenCV reads the feed, YOLO estimates supported object counts and draws boxes, and an Ollama vision-language model answers image questions and evaluates visual rules. Face-reference rules use OpenCV YuNet and SFace when a usable face is present. Triggered events are stored in SQLite with available snapshots and can notify the dashboard, Telegram, or ntfy.
