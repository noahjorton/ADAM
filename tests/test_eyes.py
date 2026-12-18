import unittest

from adam.mind.perception.eyes import Eyes


class FakeMatch:
    def __init__(self, identity_id, name="Person", similarity=0.9):
        self.identity_id = identity_id
        self.name = name
        self.similarity = similarity
        self.bbox = (1, 2, 30, 40)
        self.detection_score = 0.99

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
        self.eyes = Eyes(recognizer=self.recognizer)

    def test_reports_appearance_once_not_every_frame(self):
        self.recognizer.matches = [FakeMatch("identity-1", "Obama")]
        first = self.eyes.process_frame("frame-1")
        second = self.eyes.process_frame("frame-2")

        self.assertEqual(len(first), 1)
        self.assertEqual(first[0].change, "appeared")
        self.assertEqual(first[0].entity.label, "Obama")
        self.assertEqual(second, [])

    def test_reports_disappearance(self):
        self.recognizer.matches = [FakeMatch("identity-1", "Obama")]
        self.eyes.process_frame("frame-1")

        self.recognizer.matches = []
        changes = self.eyes.process_frame("frame-2")

        self.assertEqual(len(changes), 1)
        self.assertEqual(changes[0].change, "disappeared")
        self.assertEqual(changes[0].entity.identity_id, "identity-1")

    def test_unknown_faces_do_not_generate_identity_events(self):
        self.recognizer.matches = [FakeMatch(None, None)]
        self.assertEqual(self.eyes.process_frame("frame-1"), [])

    def test_different_identity_generates_leave_and_arrival(self):
        self.recognizer.matches = [FakeMatch("identity-1", "Obama")]
        self.eyes.process_frame("frame-1")

        self.recognizer.matches = [FakeMatch("identity-2", "Lookalike")]
        changes = self.eyes.process_frame("frame-2")

        self.assertEqual(
            {(item.change, item.entity.identity_id) for item in changes},
            {("disappeared", "identity-1"), ("appeared", "identity-2")},
        )

    def test_rejects_negative_frame_interval(self):
        with self.assertRaises(ValueError):
            Eyes(recognizer=self.recognizer, frame_interval=-1)


if __name__ == "__main__":
    unittest.main()
