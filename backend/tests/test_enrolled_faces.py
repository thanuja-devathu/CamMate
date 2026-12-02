import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch
from uuid import uuid4

import httpx
import jwt
import numpy as np
import cv2
import hashlib
import io
import json
from fastapi import FastAPI

from api.faces import create_faces_router
from app.config import Settings
from app.events import EventType
from core.auth import JWTAuthenticator
from repositories.interfaces import RepositoryError
from services.events.service import EventService
from services.faces.models import (
    FaceCandidate,
    FaceEnrollmentError,
    FaceHistoryItem,
    FaceProfile,
    FaceRecognitionError,
)
from services.faces.insightface_backend import InsightFaceScrfdBackend
from services.faces.opencv_backend import OpenCVYuNetSFaceBackend
from services.faces.quality import FaceQualityGate, FaceQualityPolicy
from services.faces.runtime import LiveFaceRunner
from services.faces.service import FaceRecognitionService


UTC = timezone.utc
ACTIVATION = datetime(2020, 1, 1, tzinfo=UTC)
SECRET = "test-only-signing-key-with-at-least-32-bytes"
ISSUER = "https://issuer.example.test"
AUDIENCE = "cammate-v2"


def token(role="viewer"):
    return jwt.encode(
        {
            "sub": "face-operator",
            "role": role,
            "iss": ISSUER,
            "aud": AUDIENCE,
            "exp": datetime.now(UTC) + timedelta(minutes=5),
        },
        SECRET,
        algorithm="HS256",
    )


def frame():
    return np.random.default_rng(42).integers(20, 230, (240, 240, 3), dtype=np.uint8)


def candidate(detection_score=0.99):
    return FaceCandidate(
        bbox=(40.0, 40.0, 200.0, 200.0),
        detection_score=detection_score,
        landmarks=np.asarray(
            [[85.0, 100.0], [155.0, 100.0], [120.0, 130.0], [95.0, 165.0], [145.0, 165.0]],
            dtype=np.float32,
        ),
    )


def quality_gate():
    return FaceQualityGate(
        FaceQualityPolicy(
            min_face_size=50,
            min_detection_score=0.8,
            min_sharpness=1,
            min_brightness=0,
            max_brightness=255,
            max_clipped_fraction=1,
            max_yaw_ratio=0.4,
            max_roll_degrees=30,
        )
    )


class FakeBackend:
    model_name = "buffalo_l"
    model_version = "buffalo_l-test"
    ready = True

    def __init__(self, detections=None, embedding=None):
        self.detections = [candidate()] if detections is None else detections
        self.embedding = np.r_[1.0, np.zeros(511, dtype=np.float32)]
        if embedding is not None:
            self.embedding = embedding
        self.detect_calls = 0
        self.embed_calls = 0

    def detect(self, image):
        self.detect_calls += 1
        return self.detections

    def embed(self, image, face_candidate):
        self.embed_calls += 1
        return self.embedding


class FakeFaceRepository:
    def __init__(self, profiles=()):
        self.profiles = list(profiles)
        self.enrollments = []
        self.matches = []
        self.deleted = []
        self.embedding_queries = 0

    async def enroll_face(self, profile, consented_by, consent_confirmed_at):
        self.enrollments.append((profile, consented_by, consent_confirmed_at))
        self.profiles.append(profile)

    async def list_faces(self, camera_id=None):
        return [profile for profile in self.profiles if camera_id is None or profile.camera_id in (None, camera_id)]

    async def list_embeddings(self, model_name, model_version, camera_id):
        self.embedding_queries += 1
        return [
            profile
            for profile in self.profiles
            if profile.embedding_model == model_name
            and profile.model_version == model_version
            and profile.camera_id in (None, camera_id)
        ]

    async def persist_match(self, match, event):
        self.matches.append((match, event))
        return True

    async def delete_face(self, face_id):
        self.deleted.append(face_id)
        self.profiles = [profile for profile in self.profiles if profile.face_id != face_id]
        return True


def service(backend, repository, activation_time=ACTIVATION):
    event_repository = AsyncMock()
    broadcaster = AsyncMock()
    return (
        FaceRecognitionService(
            backend=backend,
            quality_gate=quality_gate(),
            repository=repository,
            event_service=EventService(event_repository, broadcaster),
            activation_time=activation_time,
            match_threshold=0.6,
            event_cooldown_seconds=60,
            profile_cache_seconds=10,
        ),
        event_repository,
        broadcaster,
    )


class V2FaceQualityTests(unittest.TestCase):
    def test_quality_gate_accepts_clear_frontal_face_and_rejects_blurry_face(self):
        gate = quality_gate()
        clear = gate.evaluate(frame(), candidate())
        blurred = gate.evaluate(np.full((240, 240, 3), 120, dtype=np.uint8), candidate())

        self.assertTrue(clear.accepted)
        self.assertGreater(clear.metrics["sharpness"], 1)
        self.assertFalse(blurred.accepted)
        self.assertIn("face_too_blurry", blurred.reasons)

    def test_quality_gate_rejects_low_confidence_and_malformed_inputs(self):
        gate = quality_gate()

        low_confidence = gate.evaluate(frame(), candidate(0.2))
        bad_box = FaceCandidate(
            bbox=(float("nan"), 1.0, 20.0, 20.0),
            detection_score=0.99,
            landmarks=np.zeros((5, 2), dtype=np.float32),
        )
        malformed = gate.evaluate(frame(), bad_box)

        self.assertFalse(low_confidence.accepted)
        self.assertIn("detector_confidence_too_low", low_confidence.reasons)
        self.assertEqual(malformed.reasons, ("invalid_bbox",))

    def test_model_backend_requires_approved_rights_and_local_assets(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as directory:
            unapproved = InsightFaceScrfdBackend(Path(directory), license_acknowledged=False)
            with self.assertRaisesRegex(FaceRecognitionError, "license"):
                unapproved.load()

            approved_but_missing = InsightFaceScrfdBackend(Path(directory), license_acknowledged=True)
            with self.assertRaisesRegex(FaceRecognitionError, "missing locally"):
                approved_but_missing.load()

    def test_opencv_backend_rejects_unapproved_or_missing_weights(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FaceRecognitionError, "rights"):
                OpenCVYuNetSFaceBackend(Path(directory) / "det", Path(directory) / "rec", False).load()
            with self.assertRaisesRegex(FaceRecognitionError, "missing"):
                OpenCVYuNetSFaceBackend(Path(directory) / "det", Path(directory) / "rec", True).load()

    def test_yunet_maps_face_and_landmarks_to_original_frame(self):
        backend = OpenCVYuNetSFaceBackend(Path("."), Path("."), True)
        backend._detector = Mock()
        backend._recognizer = Mock()
        backend._detector.detect.return_value = (1, np.array([[
            20, 30, 40, 50, 25, 40, 45, 40, 35, 50, 27, 60, 43, 60, 0.9,
        ]], dtype=np.float32))
        found = backend.detect(np.zeros((2560, 2560, 3), dtype=np.uint8))
        self.assertEqual(found[0].bbox, (40, 60, 120, 160))
        np.testing.assert_array_equal(found[0].landmarks[0], [50, 80])

    def test_sface_embedding_is_padded_without_changing_cosine_similarity(self):
        backend = OpenCVYuNetSFaceBackend(Path("."), Path("."), True)
        backend._detector = Mock()
        backend._recognizer = Mock()
        backend._recognizer.feature.return_value = np.zeros(128)
        with self.assertRaisesRegex(FaceRecognitionError, "zero-length"):
            backend.embed(frame(), candidate())
        backend._recognizer.feature.return_value = np.ones(127)
        with self.assertRaisesRegex(FaceRecognitionError, "invalid embedding"):
            backend.embed(frame(), candidate())
        raw = np.arange(128, dtype=np.float32) + 1
        backend._recognizer.feature.return_value = raw
        encoded = backend.embed(frame(), candidate())
        self.assertEqual(encoded.shape, (512,))
        np.testing.assert_array_equal(encoded[128:], np.zeros(384))
        np.testing.assert_allclose(encoded[:128], raw / np.linalg.norm(raw))


class OpenCVFaceModelIntegrationTests(unittest.TestCase):
    def test_reference_image_with_installed_opencv_models(self):
        root = Path(__file__).resolve().parents[2]
        detector = root / "models/face/yunet/face_detection_yunet_2023mar.onnx"
        embedder = root / "models/face/sface/face_recognition_sface_2021dec.onnx"
        image_path = root / "demo/i1.jpg"
        if not all(path.is_file() for path in (detector, embedder, image_path)):
            self.skipTest("Approved models and authorized demo reference are not provisioned.")
        image = cv2.imread(str(image_path))
        self.assertIsNotNone(image)
        backend = OpenCVYuNetSFaceBackend(detector, embedder, True)
        faces = backend.detect(image)
        self.assertEqual(len(faces), 1)
        self.assertTrue(FaceQualityGate(FaceQualityPolicy()).evaluate(image, faces[0]).accepted)
        embedding = backend.embed(image, faces[0])
        self.assertEqual(embedding.size, 512)
        self.assertAlmostEqual(float(np.linalg.norm(embedding)), 1.0, places=5)
        np.testing.assert_array_equal(embedding[128:], np.zeros(384))


class ModelDownloadTests(unittest.TestCase):
    def test_bad_checksum_does_not_replace_existing_model(self):
        from tempfile import TemporaryDirectory
        from tools import download_face_models

        with TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "face.onnx"
            target.write_bytes(b"existing")
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({
                "face.onnx": {
                    "name": "test", "version": "1", "url": "https://example.test/face",
                    "sha256": hashlib.sha256(b"expected").hexdigest(),
                }
            }))
            with patch.object(download_face_models, "MANIFEST", manifest), \
                 patch("sys.argv", ["download_face_models", "--model-dir", str(root), "--replace"]), \
                 patch("urllib.request.urlopen", return_value=io.BytesIO(b"wrong")), \
                 patch("sys.stderr", new_callable=io.StringIO), \
                 patch("sys.stdout", new_callable=io.StringIO):
                self.assertEqual(download_face_models.main(), 1)
            self.assertEqual(target.read_bytes(), b"existing")
            self.assertEqual(sorted(p.name for p in root.iterdir()), ["face.onnx", "manifest.json"])

    def test_existing_mismatch_is_not_overwritten_without_confirmation(self):
        from tempfile import TemporaryDirectory
        from tools import download_face_models

        with TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "face.onnx"
            target.write_bytes(b"existing")
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({
                "face.onnx": {
                    "name": "test", "version": "1", "url": "https://example.test/face",
                    "sha256": hashlib.sha256(b"expected").hexdigest(),
                }
            }))
            with patch.object(download_face_models, "MANIFEST", manifest), \
                 patch("sys.argv", ["download_face_models", "--model-dir", str(root)]), \
                 patch("urllib.request.urlopen") as opener, \
                 patch("sys.stderr", new_callable=io.StringIO), \
                 patch("sys.stdout", new_callable=io.StringIO):
                self.assertEqual(download_face_models.main(), 1)
                opener.assert_not_called()
            self.assertEqual(target.read_bytes(), b"existing")


class V2FaceConfigurationTests(unittest.TestCase):
    def test_face_recognition_is_opt_in_and_requires_rights_acknowledgement(self):
        self.assertFalse(Settings(_env_file=None).v2_face_enabled)
        options = {
            "postgres_admin_dsn": "postgresql://test:test@localhost/CamMate_Test",
            "v2_activation_time": ACTIVATION,
            "v2_tracking_enabled": True,
            "v2_tracking_zone_config": Path("zones.json"),
            "v2_auth_enabled": True,
            "v2_jwt_secret": SECRET,
            "v2_jwt_issuer": ISSUER,
            "v2_jwt_audience": AUDIENCE,
            "v2_face_enabled": True,
        }
        with self.assertRaisesRegex(ValueError, "CAMMATE_ENROLLED_FACE_MODEL_LICENSE_ACK"):
            Settings(_env_file=None, **options)

        enabled = Settings(_env_file=None, **options, v2_face_model_license_ack=True)
        self.assertTrue(enabled.v2_face_enabled)
        with self.assertRaisesRegex(ValueError, "CAMMATE_ENROLLED_FACE_MATCH_THRESHOLD"):
            Settings(_env_file=None, **options, v2_face_model_license_ack=True,
                     v2_face_backend="opencv_yunet_sface")
        sface = Settings(_env_file=None, **options, v2_face_model_license_ack=True,
                         v2_face_backend="opencv_yunet_sface", v2_face_match_threshold=0.363)
        self.assertEqual(sface.v2_face_match_threshold, 0.363)


class V2FaceServiceTests(unittest.IsolatedAsyncioTestCase):
    async def test_prepared_face_results_are_side_effect_free_and_join_without_reinference(self):
        backend = FakeBackend()
        recognition, event_repository, broadcaster = service(backend, FakeFaceRepository())
        image = frame()
        prepared = await recognition.prepare_frame(image)
        json.dumps(prepared)  # durable component JSON, not numpy or model instances
        self.assertEqual((backend.detect_calls, backend.embed_calls), (1, 1))
        event_repository.persist.assert_not_awaited()
        broadcaster.broadcast.assert_not_awaited()
        events = await recognition.process_frame(
            uuid4(), uuid4(), image, datetime.now(UTC), prepared=prepared, correlation_id=10)
        self.assertEqual((backend.detect_calls, backend.embed_calls), (1, 1))
        self.assertEqual([event.event_type for event in events], [EventType.UNKNOWN_FACE])

    async def test_enrollment_requires_consent_and_exactly_one_quality_approved_face(self):
        backend = FakeBackend()
        repository = FakeFaceRepository()
        recognition, _, _ = service(backend, repository)

        with self.assertRaisesRegex(FaceEnrollmentError, "consent"):
            await recognition.enroll(frame(), "Jordan", False, "admin")
        self.assertEqual(backend.detect_calls, 0)

        profile = await recognition.enroll(frame(), " Jordan ", True, "admin")
        self.assertEqual(profile.person_name, "Jordan")
        self.assertEqual(len(profile.embedding), 2048)
        self.assertEqual(repository.enrollments[0][1], "admin")
        self.assertEqual(repository.embedding_queries, 0)

        multiple = FakeBackend(detections=[candidate(), candidate()])
        recognition, _, _ = service(multiple, FakeFaceRepository())
        with self.assertRaisesRegex(FaceEnrollmentError, "exactly one"):
            await recognition.enroll(frame(), "Jordan", True, "admin")

    async def test_low_quality_face_never_loads_profiles_embeds_or_emits_unknown(self):
        backend = FakeBackend(detections=[candidate(0.2)])
        repository = FakeFaceRepository()
        recognition, event_repository, broadcaster = service(backend, repository)

        events = await recognition.process_frame(
            uuid4(),
            uuid4(),
            frame(),
            datetime.now(UTC),
        )

        self.assertEqual(events, ())
        self.assertEqual(backend.embed_calls, 0)
        self.assertEqual(repository.embedding_queries, 0)
        event_repository.persist.assert_not_awaited()
        broadcaster.broadcast.assert_not_awaited()

    async def test_known_face_match_is_persisted_before_broadcast_and_respects_cooldown(self):
        camera_id, session_id = uuid4(), uuid4()
        embedding = np.r_[1.0, np.zeros(511, dtype=np.float32)].astype("<f4").tobytes()
        profile = FaceProfile(
            face_id=uuid4(),
            camera_id=camera_id,
            person_name="Jordan",
            embedding=embedding,
            embedding_model="buffalo_l",
            model_version="buffalo_l-test",
            created_at=ACTIVATION,
        )
        backend = FakeBackend()
        repository = FakeFaceRepository([profile])
        recognition, event_repository, broadcaster = service(backend, repository)

        first = await recognition.process_frame(camera_id, session_id, frame(), datetime.now(UTC))
        second = await recognition.process_frame(camera_id, session_id, frame(), datetime.now(UTC))

        self.assertEqual([event.event_type for event in first], [EventType.FACE_MATCHED])
        self.assertEqual(second, ())
        self.assertEqual(len(repository.matches), 1)
        self.assertEqual(event_repository.persist.await_count, 0)
        self.assertEqual(broadcaster.broadcast.await_count, 1)
        self.assertEqual(repository.matches[0][0].face_id, profile.face_id)
        self.assertNotIn("person_name", repository.matches[0][1].model_extra)

    async def test_unmatched_face_emits_unknown_event_without_identity_claim(self):
        backend = FakeBackend()
        repository = FakeFaceRepository()
        recognition, event_repository, broadcaster = service(backend, repository)

        events = await recognition.process_frame(
            uuid4(),
            uuid4(),
            frame(),
            datetime.now(UTC),
        )

        self.assertEqual([event.event_type for event in events], [EventType.UNKNOWN_FACE])
        self.assertEqual(events[0].metadata["identity_claim"], False)
        event_repository.persist.assert_awaited_once()
        broadcaster.broadcast.assert_awaited_once()
        self.assertEqual(repository.matches, [])

    async def test_failed_unknown_face_write_does_not_consume_cooldown(self):
        recognition, event_repository, _ = service(FakeBackend(), FakeFaceRepository())
        event_repository.persist.side_effect = [RepositoryError("temporary"), None]
        camera_id, session_id = uuid4(), uuid4()
        captured_at = datetime.now(UTC)
        with self.assertRaises(RepositoryError):
            await recognition.process_frame(camera_id, session_id, frame(), captured_at)
        events = await recognition.process_frame(camera_id, session_id, frame(), captured_at)
        self.assertEqual([event.event_type for event in events], [EventType.UNKNOWN_FACE])
        self.assertEqual(event_repository.persist.await_count, 2)

    async def test_failed_known_face_write_does_not_consume_cooldown(self):
        camera_id, session_id = uuid4(), uuid4()
        embedding = np.r_[1.0, np.zeros(511, dtype=np.float32)].astype("<f4").tobytes()
        profile = FaceProfile(
            face_id=uuid4(), camera_id=camera_id, person_name="Test subject", embedding=embedding,
            embedding_model="buffalo_l", model_version="buffalo_l-test", created_at=ACTIVATION,
        )
        repository = FakeFaceRepository([profile])
        repository.persist_match = AsyncMock(side_effect=[RepositoryError("temporary"), True])
        recognition, _, broadcaster = service(FakeBackend(), repository)
        captured_at = datetime.now(UTC)
        with self.assertRaises(RepositoryError):
            await recognition.process_frame(camera_id, session_id, frame(), captured_at)
        events = await recognition.process_frame(camera_id, session_id, frame(), captured_at)
        self.assertEqual([event.event_type for event in events], [EventType.FACE_MATCHED])
        self.assertEqual(repository.persist_match.await_count, 2)
        broadcaster.broadcast.assert_awaited_once()

    async def test_activation_boundary_blocks_enrollment_and_frame_history(self):
        future_activation = datetime.now(UTC) + timedelta(days=1)
        backend = FakeBackend()
        repository = FakeFaceRepository()
        recognition, _, _ = service(backend, repository, future_activation)

        with self.assertRaisesRegex(FaceEnrollmentError, "activation time"):
            await recognition.enroll(frame(), "Jordan", True, "admin")
        events = await recognition.process_frame(
            uuid4(),
            uuid4(),
            frame(),
            future_activation - timedelta(microseconds=1),
        )

        self.assertEqual(events, ())
        self.assertEqual(backend.detect_calls, 0)


class V2LiveFaceRunnerTests(unittest.IsolatedAsyncioTestCase):
    async def test_unmatched_face_without_profiles_records_partial_coverage(self):
        camera_id, session_id = uuid4(), uuid4()
        captured_at = datetime.now(UTC)
        source = Mock()
        source.status.return_value = {
            "active": True, "connected": True, "generation": 4, "connection_generation": 7,
        }
        observation = Mock(
            source_generation=4, connection_generation=7, source_frame_number=12,
            captured_at=captured_at, frame=frame(),
        )
        detector = Mock()
        detector.tracking_observation.return_value = observation
        tracking = Mock()
        tracking.status.return_value = {
            "state": "tracking", "session_id": str(session_id),
            "source_generation": 4, "connection_generation": 7,
        }
        recognition, _, _ = service(FakeBackend(), FakeFaceRepository())
        analysis = AsyncMock()
        runner = LiveFaceRunner(source, detector, tracking, recognition, camera_id, 30, analysis)

        await runner._poll()

        record = analysis.persist.await_args.args[0]
        self.assertEqual(record.status, "PARTIAL_COVERAGE")
        self.assertEqual(record.metadata["enrolled_profiles"], 0)

        profile = FaceProfile(
            face_id=uuid4(), camera_id=camera_id, person_name="Jordan",
            embedding=np.r_[1.0, np.zeros(511, dtype=np.float32)].astype("<f4").tobytes(),
            embedding_model="buffalo_l", model_version="buffalo_l-test", created_at=ACTIVATION,
        )
        recognition, _, _ = service(
            FakeBackend(detections=[candidate(), candidate(0.1)]), FakeFaceRepository([profile]),
        )
        analysis.reset_mock()
        runner = LiveFaceRunner(source, detector, tracking, recognition, camera_id, 30, analysis)
        await runner._poll()
        record = analysis.persist.await_args.args[0]
        self.assertEqual(record.status, "PARTIAL_COVERAGE")
        self.assertEqual((record.metadata["matches"], record.metadata["quality_rejected"]), (1, 1))

    async def test_runner_retries_failed_frame_and_rejects_stale_session_generation(self):
        camera_id, session_id = uuid4(), uuid4()
        source = type("Source", (), {
            "status": lambda self: {
                "active": True, "connected": True, "generation": 4, "connection_generation": 7,
            },
        })()
        observation = type("Observation", (), {
            "source_generation": 4, "connection_generation": 7, "source_frame_number": 12,
            "captured_at": datetime.now(UTC), "frame": frame(),
        })()
        detector = type("Detector", (), {"tracking_observation": lambda self: observation})()
        tracking = type("Tracking", (), {
            "status": lambda self: {
                "state": "tracking", "session_id": str(session_id),
                "source_generation": 4, "connection_generation": self.connection,
            },
            "connection": 6,
        })()
        recognition = AsyncMock()
        recognition.status = Mock(return_value={})
        recognition.process_frame.side_effect = [RepositoryError("temporary"), ()]
        runner = LiveFaceRunner(source, detector, tracking, recognition, camera_id, fps=30)
        await runner._poll()
        recognition.process_frame.assert_not_awaited()
        tracking.connection = 7
        with self.assertRaises(RepositoryError):
            await runner._poll()
        await runner._poll()
        self.assertEqual(recognition.process_frame.await_count, 2)
        self.assertEqual(runner.status()["processed_frames"], 1)

    async def test_runner_uses_active_tracking_session_and_skips_duplicate_frames(self):
        camera_id, session_id = uuid4(), uuid4()
        captured_at = datetime.now(UTC)

        class Source:
            def status(self):
                return {
                    "active": True,
                    "connected": True,
                    "generation": 4,
                    "connection_generation": 7,
                }

        class Detector:
            def tracking_observation(self):
                return type(
                    "Observation",
                    (),
                    {
                        "source_generation": 4,
                        "connection_generation": 7,
                        "source_frame_number": 12,
                        "captured_at": captured_at,
                        "frame": frame(),
                    },
                )()

        class TrackingRunner:
            def status(self):
                return {
                    "state": "tracking", "session_id": str(session_id),
                    "source_generation": 4, "connection_generation": 7,
                }

        class RecognitionService:
            def __init__(self):
                self.calls = []

            async def process_frame(self, *args):
                self.calls.append(args)
                return ()

            def status(self):
                return {"ready": True}

        recognition = RecognitionService()
        runner = LiveFaceRunner(Source(), Detector(), TrackingRunner(), recognition, camera_id, fps=30)

        await runner._poll()
        await runner._poll()

        self.assertEqual(len(recognition.calls), 1)
        self.assertEqual(recognition.calls[0][0:2], (camera_id, session_id))
        self.assertEqual(recognition.calls[0][3], captured_at)
        self.assertEqual(runner.status()["processed_frames"], 1)


class V2FaceApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        settings = Settings(
            _env_file=None,
            v2_auth_enabled=True,
            v2_jwt_secret=SECRET,
            v2_jwt_issuer=ISSUER,
            v2_jwt_audience=AUDIENCE,
        )
        self.service = AsyncMock()
        self.repository = AsyncMock()
        self.history_item = FaceHistoryItem(
            event_id=uuid4(),
            event_type="FACE_MATCHED",
            camera_id=uuid4(),
            session_id=uuid4(),
            event_time=datetime.now(UTC),
            created_at=datetime.now(UTC),
            face_id=uuid4(),
            person_name="Jordan",
            confidence=0.91,
            quality={"sharpness": 42.0},
        )
        self.repository.query_history.return_value = [self.history_item]
        self.app = FastAPI()
        self.app.include_router(
            create_faces_router(self.service, self.repository, JWTAuthenticator(settings)),
            prefix="/api/v1",
        )
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app),
            base_url="http://test",
        )
        self.addAsyncCleanup(self.client.aclose)

    async def test_history_is_admin_only_and_serialized_without_embeddings(self):
        url = "/api/v1/faces/history"
        denied = await self.client.get(url, headers={"Authorization": f"Bearer {token('viewer')}"})
        operator = await self.client.get(url, headers={"Authorization": f"Bearer {token('operator')}"})
        allowed = await self.client.get(url, headers={"Authorization": f"Bearer {token('admin')}"})

        self.assertEqual(denied.status_code, 403)
        self.assertEqual(operator.status_code, 403)
        self.assertEqual(allowed.status_code, 200)
        self.assertEqual(allowed.json()["items"][0]["face_id"], str(self.history_item.face_id))
        self.assertNotIn("embedding", allowed.json()["items"][0])
        self.assertEqual(self.repository.query_history.await_args.kwargs["limit"], 100)
        self.assertEqual(
            (await self.client.get("/api/v1/faces", headers={"Authorization": f"Bearer {token('operator')}"})).status_code,
            403,
        )

    async def test_enrollment_upload_requires_admin_and_does_not_expose_embeddings(self):
        profile = FaceProfile(
            face_id=uuid4(),
            camera_id=None,
            person_name="Jordan",
            embedding=b"\x00" * 2048,
            embedding_model="buffalo_l",
            model_version="buffalo_l-test",
            created_at=datetime.now(UTC),
        )
        self.service.enroll.return_value = profile
        ok, encoded = cv2.imencode(".jpg", frame())
        self.assertTrue(ok)
        multipart = {"image": ("face.jpg", encoded.tobytes(), "image/jpeg")}
        form = {"person_name": "Jordan", "consent_confirmed": "true"}

        denied = await self.client.post(
            "/api/v1/faces/enroll",
            data=form,
            files=multipart,
            headers={"Authorization": f"Bearer {token('operator')}"},
        )
        created = await self.client.post(
            "/api/v1/faces/enroll",
            data=form,
            files=multipart,
            headers={"Authorization": f"Bearer {token('admin')}"},
        )

        self.assertEqual(denied.status_code, 403)
        self.assertEqual(created.status_code, 201)
        self.assertNotIn("embedding", created.json())
        self.assertEqual(self.service.enroll.await_args.args[3], "face-operator")


if __name__ == "__main__":
    unittest.main()
