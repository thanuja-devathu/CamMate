"""Create the sample test video (people count goes 2 -> 4 -> 8) and print its path.

    backend/.venv/bin/python scripts/make_sample_video.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.config import get_settings  # noqa: E402
from app.sample import build_sample  # noqa: E402

if __name__ == "__main__":
    path = build_sample(get_settings().data_dir / "samples")
    print(f"Sample video ready: {path}")
    print("Dashboard: pick 'Sample video' and press Load, or serve it as a fake camera with scripts/fake_camera.py")
