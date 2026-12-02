"""Builds a small test video whose people count changes: 2 -> 4 -> 8 people (30 s each, loops).

Handy for trying rules without a camera, e.g. "more than 3 people" fires in scenes 2 and 3 and
"more than 5 people" only in scene 3. Frames are tiled copies of one public demo photo from the
Ultralytics YOLOv5 repository, downloaded once into data/samples/ (needs internet that one time).
"""
import os
from pathlib import Path

import cv2
import httpx
import numpy as np

IMAGE_URL = "https://raw.githubusercontent.com/ultralytics/yolov5/master/data/images/zidane.jpg"
SAMPLE_NAME = "sample_people.mp4"
SAMPLE_LABEL = "Sample video (2 → 4 → 8 people, loops)"
W, H, FPS, SECONDS_PER_SCENE = 1280, 720, 10, 30


def _scenes(photo: np.ndarray) -> list[np.ndarray]:
    half = cv2.resize(photo, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    two = cv2.resize(photo, (W, H), interpolation=cv2.INTER_AREA)  # 2 people
    four = np.zeros((H, W, 3), np.uint8)  # 4 people: two copies side by side
    four[H // 4 : H // 4 + H // 2, : W // 2] = half
    four[H // 4 : H // 4 + H // 2, W // 2 :] = half
    eight = np.zeros((H, W, 3), np.uint8)  # 8 people: 2x2 grid
    for r in (0, 1):
        for c in (0, 1):
            eight[r * H // 2 : (r + 1) * H // 2, c * W // 2 : (c + 1) * W // 2] = half
    return [two, four, eight]


def build_sample(folder: Path) -> Path:
    out = folder / SAMPLE_NAME
    if out.exists():
        return out
    folder.mkdir(parents=True, exist_ok=True)
    photo_path = folder / "source_photo.jpg"
    if not photo_path.exists():
        r = httpx.get(IMAGE_URL, timeout=30, follow_redirects=True)
        r.raise_for_status()
        photo_path.write_bytes(r.content)
    photo = cv2.imread(str(photo_path))
    if photo is None:
        photo_path.unlink(missing_ok=True)
        raise RuntimeError("Downloaded sample photo is not a valid image")

    partial_path = folder / "sample_people.partial.mp4"
    writer = cv2.VideoWriter(str(partial_path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    try:
        frame_number = 0
        for scene in _scenes(photo):
            for _ in range(FPS * SECONDS_PER_SCENE):
                shift = np.float32([[1, 0, 3 * np.sin(frame_number / 6)], [0, 1, 2 * np.cos(frame_number / 8)]])  # tiny camera shake
                writer.write(cv2.warpAffine(scene, shift, (W, H)))
                frame_number += 1
    finally:
        writer.release()
    os.replace(partial_path, out)
    return out
