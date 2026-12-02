"""Local-only SCRFD and InsightFace Buffalo_L ONNX inference backend."""

from pathlib import Path
from typing import Protocol

import numpy as np

from services.faces.models import FaceCandidate, FaceRecognitionError


class FaceInferenceBackend(Protocol):
    model_name: str
    model_version: str

    def detect(self, frame: np.ndarray) -> list[FaceCandidate]: ...

    def embed(self, frame: np.ndarray, candidate: FaceCandidate) -> np.ndarray: ...


class InsightFaceScrfdBackend:
    model_name = "buffalo_l"
    model_version = "buffalo_l-det_10g-w600k_r50"

    def __init__(self, model_root: Path, license_acknowledged: bool):
        self._model_root = model_root
        self._license_acknowledged = license_acknowledged
        self._detector = None
        self._recognizer = None
        self._face_align = None

    @property
    def ready(self) -> bool:
        return self._detector is not None and self._recognizer is not None

    def load(self) -> None:
        if self.ready:
            return
        if not self._license_acknowledged:
            raise FaceRecognitionError(
                "Buffalo_L use is disabled until its model license and deployment rights are approved."
            )

        model_dir = self._model_root / "models" / "buffalo_l"
        detector_path = model_dir / "det_10g.onnx"
        recognizer_path = model_dir / "w600k_r50.onnx"
        missing = [path.name for path in (detector_path, recognizer_path) if not path.is_file()]
        if missing:
            raise FaceRecognitionError(
                "Licensed Buffalo_L model files are missing locally: " + ", ".join(missing)
            )

        try:
            from insightface.model_zoo import get_model
            from insightface.utils import face_align
        except ImportError as error:
            raise FaceRecognitionError(
                "Face dependencies are unavailable; install backend/requirements-enrolled-faces.txt."
            ) from error

        try:
            detector = get_model(str(detector_path), providers=["CPUExecutionProvider"])
            recognizer = get_model(str(recognizer_path), providers=["CPUExecutionProvider"])
            if detector is None or recognizer is None:
                raise FaceRecognitionError("InsightFace could not load SCRFD and Buffalo_L recognition models.")
            detector.prepare(ctx_id=-1, input_size=(640, 640))
            recognizer.prepare(ctx_id=-1)
        except FaceRecognitionError:
            raise
        except Exception as error:
            raise FaceRecognitionError(
                f"Unable to load local Buffalo_L models: {type(error).__name__}: {error}"
            ) from error
        self._detector = detector
        self._recognizer = recognizer
        self._face_align = face_align

    def detect(self, frame: np.ndarray) -> list[FaceCandidate]:
        self.load()
        boxes, landmarks = self._detector.detect(
            frame,
            input_size=(640, 640),
            max_num=0,
            metric="default",
        )
        if boxes is None or len(boxes) == 0 or landmarks is None:
            return []
        if len(boxes) != len(landmarks):
            raise FaceRecognitionError("SCRFD returned different numbers of boxes and landmarks.")
        candidates = []
        for box, keypoints in zip(boxes, landmarks):
            candidates.append(
                FaceCandidate(
                    bbox=tuple(float(value) for value in box[:4]),
                    detection_score=float(box[4]),
                    landmarks=np.asarray(keypoints, dtype=np.float32),
                )
            )
        return candidates

    def embed(self, frame: np.ndarray, candidate: FaceCandidate) -> np.ndarray:
        self.load()
        aligned = self._face_align.norm_crop(
            frame,
            landmark=np.asarray(candidate.landmarks, dtype=np.float32),
            image_size=112,
        )
        raw = np.asarray(self._recognizer.get_feat(aligned), dtype=np.float32).reshape(-1)
        if raw.size != 512 or not np.isfinite(raw).all():
            raise FaceRecognitionError("Buffalo_L returned an invalid embedding.")
        norm = float(np.linalg.norm(raw))
        if norm <= 1e-12:
            raise FaceRecognitionError("Buffalo_L returned a zero-length embedding.")
        return raw / norm
