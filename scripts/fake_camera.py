"""Pretend to be an IP camera: serves a video file, looped, as a live MJPEG stream.

Use it to test the app's live-stream path without any hardware:

    backend/.venv/bin/python scripts/fake_camera.py path/to/video.mp4
    -> paste  http://127.0.0.1:8790/video  into the dashboard ("IP / RTSP / HTTP stream")

Options: --port 8790  --host 127.0.0.1  (use --host 0.0.0.0 to reach it from other devices)
"""
import argparse
import http.server
import sys
import time

import cv2


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", help="video file to loop (mp4, avi, mov, mkv, webm)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8790)
    args = ap.parse_args()

    probe = cv2.VideoCapture(args.video)
    if not probe.isOpened():
        sys.exit(f"Cannot open video: {args.video}")
    fps = probe.get(cv2.CAP_PROP_FPS) or 25.0
    probe.release()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path.split("?")[0] != "/video":
                self.send_error(404, "use /video")
                return
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            cap = cv2.VideoCapture(args.video)
            nxt = time.monotonic()
            try:
                while True:
                    ok, frame = cap.read()
                    if not ok:  # end of file: loop forever like a real camera
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    _, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpg)).encode() + b"\r\n\r\n" + jpg.tobytes() + b"\r\n")
                    nxt += 1.0 / fps
                    time.sleep(max(0.0, nxt - time.monotonic()))
            except (BrokenPipeError, ConnectionResetError):
                pass  # the viewer disconnected
            finally:
                cap.release()

        def log_message(self, *_) -> None:
            pass

    server = http.server.ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Fake camera running: http://{args.host}:{args.port}/video   (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
