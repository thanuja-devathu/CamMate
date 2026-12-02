"""Local OpenCV YuNet detection and SFace recognition."""

import hashlib
from pathlib import Path

import cv2
import numpy as np

from services.faces.models import FaceCandidate, FaceRecognitionError

YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
SFACE_SHA256 = "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"


def _verify_model(path: Path, expected: str) -> None:
    if not path.is_file():
        raise FaceRecognitionError(f"Required face model is missing: {path.name}")
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise FaceRecognitionError(f"Face model checksum mismatch: {path.name}")


class OpenCVYuNetSFaceBackend:
    model_name = "opencv_sface"
    model_version = "2021dec-yunet-2023mar-padded128"

    def __init__(self, detector_path: Path, embedder_path: Path, license_acknowledged: bool):
        self._detector_path = detector_path
        self._embedder_path = embedder_path
        self._license_acknowledged = license_acknowledged
        self._detector = None
        self._recognizer = None

    @property
    def ready(self) -> bool:
        return self._detector is not None and self._recognizer is not None

    def load(self) -> None:
        if self.ready:
            return
        if not self._license_acknowledged:
            raise FaceRecognitionError("Face model deployment rights must be acknowledged.")
        _verify_model(self._detector_path, YUNET_SHA256)
        _verify_model(self._embedder_path, SFACE_SHA256)
        try:
            detector = cv2.FaceDetectorYN.create(str(self._detector_path), "", (320, 320), 0.6, 0.3, 5000)
            recognizer = cv2.FaceRecognizerSF.create(str(self._embedder_path), "")
        except cv2.error as error:
            raise FaceRecognitionError("Unable to load OpenCV face models.") from error
        self._detector, self._recognizer = detector, recognizer

    def models(self):
        self.load()
        return self._detector, self._recognizer

    def detect(self, frame: np.ndarray) -> list[FaceCandidate]:
        self.load()
        if frame.ndim != 3 or frame.shape[2] != 3 or not frame.size:
            raise FaceRecognitionError("Invalid face detection frame.")
        height, width = frame.shape[:2]
        scale = min(1.0, 1280 / max(height, width))
        image = cv2.resize(frame, (int(width * scale), int(height * scale))) if scale < 1 else frame
        try:
            self._detector.setInputSize((image.shape[1], image.shape[0]))
            _, rows = self._detector.detect(image)
        except cv2.error as error:
            raise FaceRecognitionError("YuNet detection failed.") from error
        if rows is None:
            return []
        candidates = []
        for row in rows:
            x, y, w, h = (float(value) / scale for value in row[:4])
            candidates.append(FaceCandidate(
                bbox=(x, y, x + w, y + h),
                detection_score=float(row[14]),
                landmarks=np.asarray(row[4:14], dtype=np.float32).reshape(5, 2) / scale,
            ))
        return candidates

    def embed(self, frame: np.ndarray, candidate: FaceCandidate) -> np.ndarray:
        self.load()
        x1, y1, x2, y2 = candidate.bbox
        row = np.asarray([
            x1, y1, x2 - x1, y2 - y1, *candidate.landmarks.reshape(-1),
            candidate.detection_score,
        ], dtype=np.float32)
        try:
            aligned = self._recognizer.alignCrop(frame, row)
            embedding = np.asarray(self._recognizer.feature(aligned), dtype=np.float32).reshape(-1)
        except cv2.error as error:
            raise FaceRecognitionError("SFace alignment or embedding inference failed.") from error
        if embedding.size != 128 or not np.isfinite(embedding).all():
            raise FaceRecognitionError("SFace returned an invalid embedding.")
        norm = float(np.linalg.norm(embedding))
        if norm <= 1e-12:
            raise FaceRecognitionError("SFace returned a zero-length embedding.")
        # The existing 512-float PostgreSQL representation retains exact SFace cosine similarity.
        return np.pad(embedding / norm, (0, 384))
