import sqlite3
import tempfile
import unittest
from pathlib import Path

from adam.eyes import Eyes
from adam.mind.memory.visual_memory import VisualMemory


# Test doubles: deterministic face matches without a webcam or model weights.
class FakeMatch:
    def __init__(
        self, identity_id, name="Person", similarity=0.9,
        identity_status="identified", new_identity=False, person_number=None,
    ):
        self.identity_id = identity_id
        self.name = name
        self.similarity = similarity
        self.bbox = (1, 2, 30, 40)
        self.detection_score = 0.99
        self.identity_status = identity_status
        self.new_identity = new_identity
        self.person_number = person_number

    @property
    def recognized(self):
        return self.identity_id is not None


class FakeRecognizer:
    def __init__(self):
        self.matches = []

    def recognize(self, frame):
        return self.matches


# Eyes behavior: confirm presence and absence across consecutive frames.
class EyesTests(unittest.TestCase):
    def setUp(self):
        self.recognizer = FakeRecognizer()
        self.eyes = Eyes(recognizer=self.recognizer, confirm_frames=3)

    def test_reports_appearance_only_after_consecutive_frames(self):
        self.recognizer.matches = [FakeMatch("identity-1", "Obama")]
        self.assertEqual(self.eyes.process_frame("frame-1"), [])
        self.assertEqual(self.eyes.process_frame("frame-2"), [])
        changes = self.eyes.process_frame("frame-3")
        self.assertEqual(len(changes), 1)
        self.assertEqual(changes[0].change, "appeared")
        self.assertEqual(changes[0].entity.label, "Obama")
        self.assertEqual(self.eyes.process_frame("frame-4"), [])

    def test_reports_disappearance_only_after_consecutive_missing_frames(self):
        self.recognizer.matches = [FakeMatch("identity-1", "Obama")]
        for frame in range(3):
            self.eyes.process_frame(f"present-{frame}")
        self.recognizer.matches = []
        self.assertEqual(self.eyes.process_frame("missing-1"), [])
        self.assertEqual(self.eyes.process_frame("missing-2"), [])
        changes = self.eyes.process_frame("missing-3")
        self.assertEqual(len(changes), 1)
        self.assertEqual(changes[0].change, "disappeared")
        self.assertEqual(changes[0].entity.identity_id, "identity-1")

    def test_single_missed_frame_does_not_cause_disappearance(self):
        self.recognizer.matches = [FakeMatch("identity-1", "Obama")]
        for frame in range(3):
            self.eyes.process_frame(f"present-{frame}")
        self.recognizer.matches = []
        self.assertEqual(self.eyes.process_frame("missed"), [])
        self.recognizer.matches = [FakeMatch("identity-1", "Obama")]
        self.assertEqual(self.eyes.process_frame("returned"), [])
        self.assertEqual(self.eyes.process_frame("still-here"), [])

    def test_unconfirmed_face_flicker_does_not_generate_events(self):
        self.recognizer.matches = [FakeMatch("identity-1", "Obama")]
        self.assertEqual(self.eyes.process_frame("seen-once"), [])
        self.recognizer.matches = []
        self.assertEqual(self.eyes.process_frame("gone"), [])
        self.recognizer.matches = [FakeMatch("identity-1", "Obama")]
        self.assertEqual(self.eyes.process_frame("seen-again"), [])
        self.assertEqual(self.eyes.process_frame("gone-again"), [])

    def test_unknown_matches_without_ids_are_not_identity_events(self):
        self.recognizer.matches = [FakeMatch(None, None)]
        for frame in range(4):
            self.assertEqual(self.eyes.process_frame(f"frame-{frame}"), [])

    def test_new_anonymous_identity_survives_confirmation(self):
        self.recognizer.matches = [
            FakeMatch(
                "anonymous-1", None,
                identity_status="unidentified", new_identity=True,
                person_number=1,
            )
        ]
        first_events = self.eyes.process_frame("first")
        self.assertEqual(len(first_events), 1)
        self.assertEqual(first_events[0].change, "detected")
        self.assertTrue(first_events[0].entity.new_identity)
        self.assertEqual(first_events[0].entity.person_number, 1)

        self.recognizer.matches[0].new_identity = False
        self.assertEqual(self.eyes.process_frame("second"), [])
        event = self.eyes.process_frame("third")[0]
        self.assertEqual(event.change, "appeared")
        self.assertEqual(event.entity.identity_status, "unidentified")
        self.assertTrue(event.entity.new_identity)

    def test_different_identity_generates_leave_and_arrival(self):
        self.recognizer.matches = [FakeMatch("identity-1", "Obama")]
        for frame in range(3):
            self.eyes.process_frame(f"first-{frame}")
        self.recognizer.matches = [FakeMatch("identity-2", "Lookalike")]
        for frame in range(2):
            self.assertEqual(self.eyes.process_frame(f"switch-{frame}"), [])
        changes = self.eyes.process_frame("switch-3")
        self.assertEqual(
            {(item.change, item.entity.identity_id) for item in changes},
            {("disappeared", "identity-1"), ("appeared", "identity-2")},
        )

    def test_rejects_invalid_confirmation_count(self):
        for invalid in (0, -1, 1.5, True):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    Eyes(recognizer=self.recognizer, confirm_frames=invalid)

    def test_rejects_negative_frame_interval(self):
        with self.assertRaises(ValueError):
            Eyes(recognizer=self.recognizer, frame_interval=-1)


# Visual memory: verify knowledge links and persistence across process restarts.
class VisualMemoryTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database = Path(self.temp_dir.name) / "visual"

    def tearDown(self):
        self.temp_dir.cleanup()

    def _observation(self, identity_id, change="appeared"):
        from adam.eyes import VisualEntity, VisualObservation
        entity = VisualEntity(
            entity_type="person",
            identity_id=identity_id,
            label=None,
            similarity=0.0,
            bbox=(1, 2, 30, 40),
            detection_score=0.99,
            identity_status="unidentified",
            new_identity=True,
            person_number=1,
        )
        return VisualObservation(
            timestamp="2026-12-18T12:00:00+00:00",
            source="test_camera",
            change=change,
            entity=entity,
        )

    def test_records_and_links_encounters(self):
        memory = VisualMemory(database_path=self.database)
        first_id = memory.observe(self._observation("anonymous-1"))
        second_id = memory.observe(
            self._observation("anonymous-1", "disappeared")
        )

        self.assertEqual(len(memory.encounters("anonymous-1")), 2)
        self.assertIn(first_id, memory.knowledge.memories)
        self.assertIn(second_id, memory.knowledge.memories)
        self.assertEqual(
            memory.knowledge.memory_relationships[(first_id, second_id)],
            "same_face_identity_encounter",
        )
        self.assertEqual(
            memory.knowledge.recall(first_id)["entity"]["identity_status"],
            "unidentified",
        )
        self.assertEqual(
            memory.knowledge.recall(first_id)["entity"]["person_number"], 1
        )
        memory.shutdown()

        daily_file = self.database / "2026-12-18.sqlite3"
        self.assertTrue(daily_file.is_file())
        with sqlite3.connect(daily_file) as connection:
            hours = connection.execute(
                "SELECT hour FROM visual_memories ORDER BY recorded_at"
            ).fetchall()
        self.assertEqual(len(hours), 2)
        self.assertTrue(all(0 <= hour[0] <= 23 for hour in hours))

    def test_memories_and_links_survive_restart(self):
        first = VisualMemory(database_path=self.database)
        first_id = first.observe(self._observation("anonymous-2"))
        second_id = first.observe(
            self._observation("anonymous-2", "disappeared")
        )
        first.shutdown()

        restored = VisualMemory(database_path=self.database)
        try:
            self.assertEqual(
                restored.encounters("anonymous-2"),
                [first_id, second_id],
            )
            self.assertIn(first_id, restored.knowledge.memories)
            self.assertIn(second_id, restored.knowledge.memories)
            self.assertEqual(
                restored.knowledge.memory_relationships[(first_id, second_id)],
                "same_face_identity_encounter",
            )
        finally:
            restored.shutdown()


if __name__ == "__main__":
    unittest.main()
