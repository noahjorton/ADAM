import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from adam.mind.perception.face_recognition import FaceRecognizer


class FakeFace:
    def __init__(self, embedding, score=0.99, bbox=(10, 20, 110, 120)):
        self.normed_embedding = np.asarray(embedding, dtype=np.float32)
        self.det_score = score
        self.bbox = np.asarray(bbox, dtype=np.float32)


class FakeFaceAnalysis:
    def __init__(self, frames):
        self.frames = frames

    def get(self, frame):
        return self.frames[frame]


class FaceRecognizerTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database = Path(self.temp_dir.name) / "faces.sqlite3"
        self.frames = {
            "enrollment": [FakeFace([1.0, 0.0, 0.0])],
            "same_person": [FakeFace([0.99, 0.01, 0.0])],
            "different_person": [FakeFace([0.0, 1.0, 0.0])],
            "no_face": [],
            "weak_detection": [FakeFace([1.0, 0.0, 0.0], score=0.2)],
        }
        self.app = FakeFaceAnalysis(self.frames)
        self.recognizer = FaceRecognizer(
            database_path=self.database,
            threshold=0.8,
            min_detection_score=0.6,
            app=self.app,
        )

    def tearDown(self):
        self.recognizer.close()
        self.temp_dir.cleanup()

    def test_enroll_and_recognize_same_person(self):
        identity_id = self.recognizer.enroll("enrollment", "Noah")
        match = self.recognizer.recognize("same_person")[0]

        self.assertEqual(match.identity_id, identity_id)
        self.assertEqual(match.name, "Noah")
        self.assertTrue(match.recognized)
        self.assertGreaterEqual(match.similarity, 0.8)

    def test_unknown_face_is_not_assigned_an_identity(self):
        self.recognizer.enroll("enrollment", "Noah")
        match = self.recognizer.recognize("different_person")[0]

        self.assertFalse(match.recognized)
        self.assertIsNone(match.identity_id)
        self.assertIsNone(match.name)

    def test_identity_persists_after_reopening_database(self):
        identity_id = self.recognizer.enroll("enrollment", "Noah")
        self.recognizer.close()

        reopened = FaceRecognizer(
            database_path=self.database,
            threshold=0.8,
            min_detection_score=0.6,
            app=self.app,
        )
        try:
            match = reopened.recognize("same_person")[0]
            self.assertEqual(match.identity_id, identity_id)
            self.assertEqual(reopened.list_identities()[0]["name"], "Noah")
        finally:
            reopened.close()

    def test_forget_deletes_identity(self):
        identity_id = self.recognizer.enroll("enrollment", "Noah")

        self.assertTrue(self.recognizer.forget(identity_id))
        self.assertFalse(self.recognizer.forget(identity_id))
        self.assertEqual(self.recognizer.list_identities(), [])
        self.assertFalse(self.recognizer.recognize("same_person")[0].recognized)

    def test_enrollment_rejects_missing_or_weak_face(self):
        with self.assertRaises(ValueError):
            self.recognizer.enroll("no_face", "Noah")
        with self.assertRaises(ValueError):
            self.recognizer.enroll("weak_detection", "Noah")


if __name__ == "__main__":
    unittest.main()
