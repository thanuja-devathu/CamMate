"""Face matching: OpenCV YuNet finds faces, SFace turns each into a 128-number embedding, cosine similarity compares them.

Runs on CPU with the OpenCV already installed (no extra Python packages). The two small ONNX models are downloaded once
into data/models/face and verified against pinned SHA-256 checksums.
"""
import hashlib
import logging
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import get_settings
from services.faces.opencv_backend import OpenCVYuNetSFaceBackend

log = logging.getLogger("faces")

BASE = "https://github.com/opencv/opencv_zoo/raw/main/models"
MODELS = {
    "face_detection_yunet_2023mar.onnx": (
        f"{BASE}/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
    "face_recognition_sface_2021dec.onnx": (
        f"{BASE}/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    ),
}
MAX_DETECT_SIDE = 1280  # larger frames are downscaled for detection
MAX_FACES = 12  # faces compared per frame (largest first)
MAX_RESTORATION_FACE_WIDTH = 160
RETRY_AFTER = 60.0  # seconds between attempts to load after a failure
GFPGAN_TEMPLATE = np.array([
    [192.98138, 239.94708], [318.90277, 240.1936], [256.63416, 314.01935],
    [201.26117, 371.41043], [313.08905, 371.15118],
], dtype=np.float32)
RESTORATION_MODEL = (
    "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth",
    "e2cd4703ab14f4d01fd1383a8a8b266f9a5833dacee8e6a79d3bf21a1b6be5ad",
)


class FaceError(RuntimeError):
    pass


@dataclass
class Face:
    box: tuple[int, int, int, int]  # x, y, w, h in the original frame
    score: float  # detector confidence
    embedding: np.ndarray
    aligned: np.ndarray
    restoration_aligned: np.ndarray | None
    restored_embedding: np.ndarray | None = None
    restored_crop: np.ndarray | None = None
    restoration_error: str | None = None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class FaceEngine:
    def __init__(self) -> None:
        self.s = get_settings()
        self.enabled = self.s.face_enabled
        self.error: str | None = None
        self._lock = threading.Lock()
        self._restore_lock = threading.Lock()
        self._det = None
        self._rec = None
        self._failed_at = 0.0
        self._restorer = None
        self._restore_error: str | None = None
        self._restore_failed_at = 0.0
        self._shared_backend: OpenCVYuNetSFaceBackend | None = None

    def use_backend(self, backend: OpenCVYuNetSFaceBackend) -> None:
        """Reuse the configured YuNet/SFace instance without enrolling reference photos."""
        self._shared_backend = backend
        self.enabled = True

    @property
    def ready(self) -> bool:
        return self._det is not None

    def _ensure_models(self) -> dict[str, Path]:
        folder = self.s.data_dir / "models" / "face"
        folder.mkdir(parents=True, exist_ok=True)
        paths = {}
        for name, (url, digest) in MODELS.items():
            path = folder / name
            if not path.exists() or _sha256(path) != digest:
                partial_path = path.with_suffix(".part")
                log.info("Downloading %s", name)
                try:
                    with urllib.request.urlopen(url, timeout=60) as response, partial_path.open("wb") as out:  # noqa: S310 - pinned https URL
                        while chunk := response.read(1 << 20):
                            out.write(chunk)
                    if _sha256(partial_path) != digest:
                        raise FaceError(f"Downloaded {name} does not match its expected checksum")
                    partial_path.replace(path)
                finally:
                    partial_path.unlink(missing_ok=True)
            paths[name] = path
        return paths

    def load(self) -> None:
        """Load (and if needed download) the models. Raises FaceError; failures are retried after RETRY_AFTER s."""
        if not self.enabled:
            raise FaceError("Face matching is disabled (FACE_ENABLED=false)")
        with self._lock:
            if self._det is not None:
                return
            if self._failed_at and time.monotonic() - self._failed_at < RETRY_AFTER:
                raise FaceError(self.error or "Face models are unavailable")
            try:
                if self._shared_backend is not None:
                    self._shared_backend.load()
                    detector, recognizer = self._shared_backend.models()
                else:
                    paths = self._ensure_models()
                    detector = cv2.FaceDetectorYN.create(
                        str(paths["face_detection_yunet_2023mar.onnx"]), "", (320, 320), self.s.face_detect_conf, 0.3, 5000)
                    recognizer = cv2.FaceRecognizerSF.create(str(paths["face_recognition_sface_2021dec.onnx"]), "")
                self._rec, self._det = recognizer, detector
                self.error = None
            except Exception as e:  # noqa: BLE001 - e.g. offline on first start
                self._det = self._rec = None
                self._failed_at = time.monotonic()
                self.error = f"{type(e).__name__}: {e}"
                log.warning("Face models unavailable: %s", self.error)
                raise FaceError(f"Face models unavailable: {self.error}") from e

    def detect(self, frame: np.ndarray) -> tuple[list[Face], int]:
        try:
            return self._detect(frame)
        except cv2.error as e:
            self.error = f"Face inference failed: {e}"
            raise FaceError(self.error) from e

    def _detect(self, frame: np.ndarray) -> tuple[list[Face], int]:
        """Faces large enough to compare (largest first) plus the number of faces skipped for being too small."""
        self.load()
        h, w = frame.shape[:2]
        scale = min(1.0, MAX_DETECT_SIDE / max(h, w))
        detection_image = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else frame
        with self._lock:
            self._det.setInputSize((detection_image.shape[1], detection_image.shape[0]))
            _, found = self._det.detect(detection_image)
            rows = [] if found is None else sorted(
                (row for row in found if float(row[14]) >= self.s.face_detect_conf),
                key=lambda f: -float(f[2] * f[3]))
            faces: list[Face] = []
            small = 0
            for row in rows:
                if row[2] / scale < self.s.face_min_size:
                    small += 1
                    continue
                if len(faces) >= MAX_FACES:
                    break
                aligned = self._rec.alignCrop(detection_image, row)
                emb = self._rec.feature(aligned)
                restoration_aligned = None
                restoration_error = None
                try:
                    # YuNet's eye and mouth-corner order is reversed from GFPGAN's FFHQ template.
                    landmarks = row[4:14].reshape((5, 2)).astype(np.float32)[[1, 0, 2, 4, 3]] / scale
                    affine = cv2.estimateAffinePartial2D(
                        landmarks, GFPGAN_TEMPLATE, method=cv2.LMEDS,
                    )[0]
                    if affine is None:
                        raise FaceError("Could not align detected face for restoration")
                    restoration_aligned = cv2.warpAffine(
                        frame, affine, (512, 512), borderMode=cv2.BORDER_CONSTANT,
                        borderValue=(135, 133, 132),
                    )
                except cv2.error as error:
                    restoration_error = f"Could not align detected face for restoration: {error}"
                x, y, bw, bh = (float(coordinate) / scale for coordinate in row[:4])
                faces.append(Face((int(x), int(y), int(bw), int(bh)), float(row[14]), emb, aligned,
                                  restoration_aligned, restoration_error=restoration_error))
        return faces, small

    def similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        with self._lock:
            return float(self._rec.match(a, b, cv2.FaceRecognizerSF_FR_COSINE))

    def restore_embedding(self, face: Face) -> tuple[np.ndarray, np.ndarray]:
        """Return a restored-face embedding and crop for review-only matching."""
        if not self.s.face_restore_enabled:
            raise FaceError("Face restoration is disabled (FACE_RESTORE_ENABLED=false)")
        if face.restored_embedding is not None and face.restored_crop is not None:
            return face.restored_embedding, face.restored_crop
        if face.restoration_error:
            raise FaceError(face.restoration_error)
        if face.restoration_aligned is None:
            raise FaceError("Detected face could not be aligned for restoration")

        with self._restore_lock:
            if face.restored_embedding is not None and face.restored_crop is not None:
                return face.restored_embedding, face.restored_crop
            if self._restore_failed_at and time.monotonic() - self._restore_failed_at < RETRY_AFTER:
                raise FaceError(self._restore_error or "Face restoration model is unavailable")
            try:
                self.load()
                if self._restorer is None:
                    import torch
                    from torchvision.transforms import functional

                    # BasicSR 1.4.2 imports this removed torchvision path during package initialization.
                    sys.modules.setdefault("torchvision.transforms.functional_tensor", functional)
                    from gfpgan.archs.gfpganv1_clean_arch import GFPGANv1Clean

                    model_path = self._ensure_restoration_model()
                    restorer = GFPGANv1Clean(
                        out_size=512, num_style_feat=512, channel_multiplier=2,
                        decoder_load_path=None, fix_decoder=False, num_mlp=8, input_is_latent=True,
                        different_w=True, narrow=1, sft_half=True,
                    )
                    try:
                        checkpoint = torch.load(str(model_path), map_location="cpu", weights_only=True)
                    except TypeError:
                        checkpoint = torch.load(str(model_path), map_location="cpu")
                    state = checkpoint.get("params_ema") or checkpoint.get("params")
                    if not isinstance(state, dict):
                        raise FaceError("GFPGAN checkpoint has no model parameters")
                    restorer.load_state_dict(state, strict=True)
                    self._restorer = restorer.eval().to(torch.device("cpu"))
                input_rgb = cv2.cvtColor(face.restoration_aligned, cv2.COLOR_BGR2RGB)
                input_tensor = torch.from_numpy(np.ascontiguousarray(input_rgb.transpose(2, 0, 1)))
                input_tensor = (input_tensor.float().div(255.0).sub(0.5).div(0.5)).unsqueeze(0)
                with torch.no_grad():
                    output = self._restorer(input_tensor, return_rgb=False)[0]
                output = output.squeeze(0).float().detach().cpu().clamp(-1, 1)
                restored_rgb = ((output + 1.0) * 127.5).round().numpy().transpose(1, 2, 0).astype(np.uint8)
                restored = cv2.cvtColor(restored_rgb, cv2.COLOR_RGB2BGR)
                with self._lock:
                        self._det.setInputSize((restored.shape[1], restored.shape[0]))
                        _, restored_faces = self._det.detect(restored)
                        if restored_faces is None:
                            raise FaceError("SFace could not redetect the restored face")
                        aligned_restored = self._rec.alignCrop(restored, restored_faces[0])
                        embedding = self._rec.feature(aligned_restored)
                face.restored_embedding = embedding
                face.restored_crop = restored
                self._restore_error = None
                self._restore_failed_at = 0.0
                return embedding, restored
            except Exception as error:  # noqa: BLE001 - optional model, download, or inference failure
                self._restore_error = f"{type(error).__name__}: {error}"
                self._restore_failed_at = time.monotonic()
                face.restoration_error = self._restore_error
                log.warning("Face restoration unavailable: %s", self._restore_error)
                raise FaceError(f"Face restoration unavailable: {self._restore_error}") from error

    def _ensure_restoration_model(self) -> Path:
        folder = self.s.data_dir / "models" / "face-restoration"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "GFPGANv1.4.pth"
        url, digest = RESTORATION_MODEL
        if not path.exists() or _sha256(path) != digest:
            partial_path = path.with_suffix(".part")
            log.info("Downloading GFPGAN v1.4 face restoration model")
            try:
                with urllib.request.urlopen(url, timeout=60) as response, partial_path.open("wb") as out:  # noqa: S310 - pinned https URL
                    while chunk := response.read(1 << 20):
                        out.write(chunk)
                if _sha256(partial_path) != digest:
                    raise FaceError("Downloaded GFPGAN model does not match its expected checksum")
                partial_path.replace(path)
            finally:
                partial_path.unlink(missing_ok=True)
        return path

    def classify_reference(self, image: np.ndarray) -> dict:
        """Decide how a reference photo can be used.

        kind 'face'    -> exactly one usable face (embedding returned)
        kind 'object'  -> no face found; falls back to the (approximate) vision-model comparison
        kind 'invalid' -> unusable as a face reference (several faces, too small); message tells the user what to fix
        """
        if not self.enabled:
            return {"kind": "object", "faces": 0, "embedding": None,
                    "message": "Face matching is disabled on this server, so the vision model compares appearance only (unreliable for identity)."}
        try:
            faces, small = self.detect(image)
        except FaceError as e:
            return {"kind": "invalid", "faces": 0, "embedding": None, "message": str(e)}
        total = len(faces) + small
        if total == 0:
            return {"kind": "object", "faces": 0, "embedding": None,
                    "message": "No face found. The vision model will compare overall appearance, which is approximate and not suitable for identifying a person."}
        if total > 1:
            return {"kind": "invalid", "faces": total, "embedding": None,
                    "message": f"{total} faces found. Use a photo that contains only the person to look for (crop the others out)."}
        if not faces:
            return {"kind": "invalid", "faces": 1, "embedding": None,
                    "message": f"The face is smaller than {self.s.face_min_size}px. Use a larger, sharper, front-facing photo."}
        return {"kind": "face", "faces": 1, "embedding": faces[0].embedding,
                "message": "One face found. Camera faces will be compared with it by a dedicated face-recognition model."}

    def reference_embedding(self, path: Path) -> np.ndarray:
        reference_image = cv2.imread(str(path))
        if reference_image is None:
            raise FaceError("Reference image is missing or unreadable")
        result = self.classify_reference(reference_image)
        if result["kind"] != "face":
            raise FaceError(result["message"])
        return result["embedding"]

    def status(self) -> dict:
        return {"enabled": self.enabled, "ready": self.ready, "error": self.error,
                "match_threshold": self.s.face_match_threshold, "possible_threshold": self.s.face_possible_threshold,
                "restoration": {"enabled": self.s.face_restore_enabled, "ready": self._restorer is not None,
                                "error": self._restore_error}}


def crop_face(frame: np.ndarray, box: tuple[int, int, int, int], margin: float = 0.4, side: int = 256) -> np.ndarray:
    x, y, w, h = box
    mx, my = int(w * margin), int(h * margin)
    x1, y1 = max(0, x - mx), max(0, y - my)
    x2, y2 = min(frame.shape[1], x + w + mx), min(frame.shape[0], y + h + my)
    if x2 <= x1 or y2 <= y1:
        raise FaceError("Detected face falls outside the frame")
    crop = frame[y1:y2, x1:x2]
    scale = side / max(crop.shape[:2])
    if scale < 1:
        crop = cv2.resize(crop, (int(crop.shape[1] * scale), int(crop.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    return crop
