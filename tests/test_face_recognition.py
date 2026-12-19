import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from adam.mind.perception.face_recognition import FaceRecognizer


# Fake model outputs keep tests independent of webcam and model downloads.
class FakeFace:
    def __init__(self, embedding, score=0.99, bbox=(10, 20, 110, 120)):
        self.normed_embedding = np.asarray(embedding, dtype=np.float32)
        self.det_score = score
        self.bbox = np.asarray(bbox, dtype=np.float32)


class FakeFaceAnalysis:
    def __init__(self, frames):
        self.frames = frames

    def get(self, frame):
        if isinstance(frame, np.ndarray):
            return self.frames["image"]
        return self.frames[frame]


# Face recognition behavior and persistent identity database tests.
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
            "another_person": [FakeFace([0.0, 0.0, 1.0])],
            "third_person": [FakeFace([1.0, 1.0, 0.0])],
            "image": [FakeFace([0.0, 1.0, 0.0])],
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

    def test_auto_enrollment_creates_persistent_anonymous_identity(self):
        self.recognizer.auto_enroll_unknown = True
        first = self.recognizer.recognize("different_person")[0]

        self.assertTrue(first.recognized)
        self.assertTrue(first.new_identity)
        self.assertEqual(first.identity_status, "unidentified")

        repeated = self.recognizer.recognize("different_person")[0]
        self.assertEqual(repeated.identity_id, first.identity_id)
        self.assertFalse(repeated.new_identity)

    def test_legacy_identity_migrates_without_changing_its_uuid(self):
        legacy_database = Path(self.temp_dir.name) / "legacy.sqlite3"
        legacy_id = "existing-face-uuid"
        connection = sqlite3.connect(legacy_database)
        connection.execute(
            """
            CREATE TABLE identities (
                identity_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                embedding BLOB NOT NULL,
                created_at TEXT NOT NULL,
                last_seen_at TEXT,
                identity_status TEXT NOT NULL DEFAULT 'identified'
            )
            """
        )
        connection.execute(
            """
            INSERT INTO identities
                (identity_id, name, embedding, created_at, identity_status)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                legacy_id,
                "Unidentified person",
                np.asarray([1.0, 0.0, 0.0], dtype=np.float32).tobytes(),
                "2026-12-18T00:00:00+00:00",
                "unidentified",
            ),
        )
        connection.commit()
        connection.close()

        migrated = FaceRecognizer(
            database_path=legacy_database,
            threshold=0.8,
            app=self.app,
        )
        try:
            with patch.object(
                FaceRecognizer, "_capture_face_image", return_value=b"legacy-jpeg"
            ):
                match = migrated.recognize("same_person")[0]
            self.assertEqual(match.identity_id, legacy_id)
            self.assertEqual(match.name, "Person #1")
            self.assertEqual(match.person_number, 1)
            self.assertEqual(migrated.get_reference_image(legacy_id), b"legacy-jpeg")
            self.assertTrue(migrated.list_identities()[0]["has_reference_image"])
        finally:
            migrated.close()

    def test_person_numbers_are_sequential_and_never_reused(self):
        self.recognizer.auto_enroll_unknown = True
        first = self.recognizer.recognize("different_person")[0]
        second = self.recognizer.recognize("another_person")[0]

        self.assertEqual((first.person_number, first.name), (1, "Person #1"))
        self.assertEqual((second.person_number, second.name), (2, "Person #2"))
        self.assertTrue(self.recognizer.forget(first.identity_id))

        third = self.recognizer.recognize("third_person")[0]
        self.assertEqual((third.person_number, third.name), (3, "Person #3"))

    def test_first_detection_stores_retrievable_reference_image(self):
        self.recognizer.auto_enroll_unknown = True

        with patch.object(
            FaceRecognizer, "_capture_face_image", return_value=b"jpeg-reference"
        ):
            match = self.recognizer.recognize("different_person")[0]

        stored = self.recognizer.get_reference_image(match.identity_id)
        self.assertEqual(stored, b"jpeg-reference")
        self.assertTrue(self.recognizer.list_identities()[0]["has_reference_image"])

    def test_operator_can_identify_an_anonymous_record(self):
        self.recognizer.auto_enroll_unknown = True
        match = self.recognizer.recognize("different_person")[0]

        self.assertTrue(self.recognizer.identify(match.identity_id, "Guest"))
        identified = self.recognizer.recognize("different_person")[0]
        self.assertEqual(identified.name, "Guest")
        self.assertEqual(identified.identity_status, "identified")

    def test_enrollment_rejects_missing_or_weak_face(self):
        with self.assertRaises(ValueError):
            self.recognizer.enroll("no_face", "Noah")
        with self.assertRaises(ValueError):
            self.recognizer.enroll("weak_detection", "Noah")


if __name__ == "__main__":
    unittest.main()
