import unittest

from adam.eyes import Eyes
from adam.mind.memory.visual_memory import VisualMemory


class FakeMatch:
    def __init__(
        self, identity_id, name="Person", similarity=0.9,
        identity_status="identified", new_identity=False,
    ):
        self.identity_id = identity_id
        self.name = name
        self.similarity = similarity
        self.bbox = (1, 2, 30, 40)
        self.detection_score = 0.99
        self.identity_status = identity_status
        self.new_identity = new_identity

    @property
    def recognized(self):
        return self.identity_id is not None


class FakeRecognizer:
    def __init__(self):
        self.matches = []

    def recognize(self, frame):
        return self.matches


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
                "anonymous-1", "Unidentified person",
                identity_status="unidentified", new_identity=True,
            )
        ]
        self.eyes.process_frame("first")
        self.recognizer.matches[0].new_identity = False
        self.eyes.process_frame("second")
        event = self.eyes.process_frame("third")[0]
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


class VisualMemoryTests(unittest.TestCase):
    def test_records_and_links_encounters(self):
        memory = VisualMemory()
        eyes = Eyes(recognizer=FakeRecognizer(), confirm_frames=1)
        recognizer = eyes.recognizer
        recognizer.matches = [FakeMatch(
            "anonymous-1", "Unidentified person",
            identity_status="unidentified", new_identity=True,
        )]
        first = eyes.process_frame("frame-1")[0]
        first_id = memory.observe(first)

        recognizer.matches = []
        eyes.process_frame("frame-2")

        recognizer.matches = [FakeMatch(
            "anonymous-1", "Unidentified person",
            identity_status="unidentified",
        )]
        second = eyes.process_frame("frame-3")[0]
        second_id = memory.observe(second)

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


if __name__ == "__main__":
    unittest.main()
