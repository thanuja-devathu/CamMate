"""Pre-embedding image quality checks for face recognition."""

from dataclasses import dataclass
from math import atan2, degrees, hypot

import cv2
import numpy as np

from services.faces.models import FaceCandidate, FaceQualityResult


@dataclass(frozen=True)
class FaceQualityPolicy:
    min_face_size: int = 80
    min_detection_score: float = 0.8
    min_sharpness: float = 35.0
    min_brightness: float = 35.0
    max_brightness: float = 220.0
    max_clipped_fraction: float = 0.2
    max_yaw_ratio: float = 0.2
    max_roll_degrees: float = 20.0


class FaceQualityGate:
    def __init__(self, policy: FaceQualityPolicy):
        self._policy = policy

    def evaluate(self, frame: np.ndarray, candidate: FaceCandidate) -> FaceQualityResult:
        reasons: list[str] = []
        if frame.ndim != 3 or frame.shape[2] != 3:
            return FaceQualityResult(False, ("invalid_frame",))
        height, width = frame.shape[:2]
        bbox = np.asarray(candidate.bbox, dtype=np.float32)
        if bbox.shape != (4,) or not np.isfinite(bbox).all():
            return FaceQualityResult(False, ("invalid_bbox",))
        x1, y1, x2, y2 = bbox
        if x2 <= x1 or y2 <= y1:
            return FaceQualityResult(False, ("invalid_bbox",))
        left, top = max(0, int(x1)), max(0, int(y1))
        right, bottom = min(width, int(x2)), min(height, int(y2))
        face_width, face_height = right - left, bottom - top
        metrics: dict[str, float] = {
            "detection_score": float(candidate.detection_score),
            "face_width": float(max(0, face_width)),
            "face_height": float(max(0, face_height)),
        }

        if face_width < self._policy.min_face_size or face_height < self._policy.min_face_size:
            reasons.append("face_too_small")
        if not np.isfinite(candidate.detection_score) or candidate.detection_score < self._policy.min_detection_score:
            reasons.append("detector_confidence_too_low")

        landmarks = np.asarray(candidate.landmarks, dtype=np.float32)
        if landmarks.shape != (5, 2) or not np.isfinite(landmarks).all():
            reasons.append("invalid_landmarks")
        elif face_width > 0 and face_height > 0:
            eye_span = hypot(
                float(landmarks[1, 0] - landmarks[0, 0]),
                float(landmarks[1, 1] - landmarks[0, 1]),
            )
            eye_angle = abs(degrees(atan2(
                float(landmarks[1, 1] - landmarks[0, 1]),
                float(landmarks[1, 0] - landmarks[0, 0]),
            )))
            eye_center_x = float((landmarks[0, 0] + landmarks[1, 0]) / 2)
            yaw_ratio = abs(float(landmarks[2, 0]) - eye_center_x) / eye_span if eye_span > 0 else float("inf")
            metrics.update(eye_span=eye_span, yaw_ratio=yaw_ratio, roll_degrees=eye_angle)
            if eye_span < face_width * 0.18:
                reasons.append("landmark_geometry_invalid")
            if yaw_ratio > self._policy.max_yaw_ratio:
                reasons.append("pose_yaw_too_large")
            if eye_angle > self._policy.max_roll_degrees:
                reasons.append("pose_roll_too_large")

        if face_width > 0 and face_height > 0:
            crop = frame[top:bottom, left:right]
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            brightness = float(gray.mean())
            clipped_fraction = float(np.mean((gray <= 5) | (gray >= 250)))
            metrics.update(
                sharpness=sharpness,
                brightness=brightness,
                clipped_fraction=clipped_fraction,
            )
            if sharpness < self._policy.min_sharpness:
                reasons.append("face_too_blurry")
            if brightness < self._policy.min_brightness or brightness > self._policy.max_brightness:
                reasons.append("exposure_out_of_range")
            if clipped_fraction > self._policy.max_clipped_fraction:
                reasons.append("exposure_clipped")
        else:
            reasons.append("face_outside_frame")

        return FaceQualityResult(not reasons, tuple(reasons), metrics)
