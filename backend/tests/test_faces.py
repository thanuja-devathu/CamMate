import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from app import db
from app.config import Settings
from app.faces import MODELS, FaceEngine, crop_face
from tests.pg_support import PostgresTestCase, requires_postgres

ROOT = Path(__file__).resolve().parents[2]
PHOTO = ROOT / "data" / "samples" / "source_photo.jpg"
MODEL_DIR = ROOT / "data" / "models" / "face"
HAVE_ASSETS = PHOTO.exists() and all((MODEL_DIR / name).exists() for name in MODELS)


@unittest.skipUnless(HAVE_ASSETS, "needs the demo photo and the face models already cached under data/")
class FaceMatchingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        (self.dir / "models").mkdir()
        (self.dir / "models" / "face").symlink_to(MODEL_DIR)
        for sub in ("refs", "snapshots"):
            (self.dir / sub).mkdir()
        self.settings = Settings(_env_file=None, data_dir=self.dir, face_confirmations=2,
                                 face_match_threshold=0.60, face_possible_threshold=0.363,
                                 face_restore_enabled=False)
        with patch("app.faces.get_settings", return_value=self.settings):
            self.engine = FaceEngine()
        self.photo = cv2.imread(str(PHOTO))
        faces, _ = self.engine.detect(self.photo)
        self.assertEqual(len(faces), 2)
        self.a, self.b = faces
        cv2.imwrite(str(self.dir / "refs" / "a.jpg"), crop_face(self.photo, self.a.box, margin=0.8, side=400))
        cv2.imwrite(str(self.dir / "refs" / "b.jpg"), crop_face(self.photo, self.b.box, margin=0.8, side=400))

    def test_classify_reference(self):
        self.assertEqual(self.engine.classify_reference(self.photo)["kind"], "invalid")  # two faces
        self.assertEqual(self.engine.classify_reference(np.full((300, 300, 3), 127, np.uint8))["kind"], "object")
        one = self.engine.classify_reference(cv2.imread(str(self.dir / "refs" / "a.jpg")))
        self.assertEqual((one["kind"], one["embedding"].shape), ("face", (1, 128)))
        tiny = cv2.resize(cv2.imread(str(self.dir / "refs" / "a.jpg")), (60, 60))
        self.assertEqual(self.engine.classify_reference(tiny)["kind"], "invalid")

    def test_different_people_score_far_below_possible_threshold(self):
        score = self.engine.similarity(self.a.embedding, self.b.embedding)
        self.assertLess(score, self.settings.face_possible_threshold)


@requires_postgres
class ReviewTests(PostgresTestCase):
    def test_only_possible_matches_can_be_reviewed(self):
        possible = db.add_event(1, "r", "possible", None, ["alarm"], {"kind": "face_possible", "review": "pending"})
        strong = db.add_event(1, "r", "strong", None, ["alarm"], {"kind": "face_match"})
        plain = db.add_event(1, "r", "plain", None, ["alarm"])
        self.assertTrue(db.set_event_review(possible, "confirmed"))
        self.assertEqual(db.get_event(possible)["review"], "confirmed")
        self.assertTrue(db.set_event_review(possible, "rejected"))  # a mistaken click can be corrected
        self.assertFalse(db.set_event_review(strong, "confirmed"))
        self.assertFalse(db.set_event_review(plain, "confirmed"))
        self.assertFalse(db.set_event_review(999, "confirmed"))


if __name__ == "__main__":
    unittest.main()
