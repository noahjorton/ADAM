"""Tests for privileged Learning Mode and reviewed teaching records."""

import tempfile
import unittest
from pathlib import Path

from adam.learning import LearningMode
from adam.mind.knowledge.knowledge import Knowledge


class LearningModeTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temp_dir.name) / "learning.sqlite3"
        self.knowledge = Knowledge()
        self.learning = LearningMode(
            knowledge=self.knowledge,
            database_path=self.database_path,
        )
        self.pin = "184726395018"
        self.learning.configure_pin(self.pin)

    def tearDown(self):
        self.learning.shutdown()
        self.temp_dir.cleanup()

    def test_learning_mode_requires_configured_pin(self):
        self.learning.shutdown()
        unconfigured = LearningMode(database_path=self.database_path)
        try:
            with self.assertRaises(PermissionError):
                unconfigured.activate(self.pin)
            self.assertFalse(unconfigured.active)
        finally:
            unconfigured.shutdown()
        self.learning = LearningMode(
            knowledge=self.knowledge,
            database_path=self.database_path,
        )

    def test_pin_must_be_exactly_twelve_digits(self):
        for pin in ("123", "12345678901", "1234567890123", "12345678901a"):
            with self.subTest(pin=pin):
                with self.assertRaises(ValueError):
                    self.learning.configure_pin(pin)

    def test_only_valid_pin_activates_session(self):
        with self.assertRaises(PermissionError):
            self.learning.activate("000000000000")
        session_id = self.learning.activate(self.pin)
        self.assertTrue(self.learning.active)
        self.assertEqual(self.learning.session["session_id"], session_id)
        self.assertEqual(
            self.learning.session["authorization_method"], "pin"
        )

    def test_lessons_require_active_learning_mode(self):
        with self.assertRaises(PermissionError):
            self.learning.propose({"observation": "object-1"})

    def test_confirmed_lesson_enters_knowledge_with_provenance(self):
        self.learning.activate(self.pin)
        lesson_id = self.learning.propose(
            {"observations": ["visual-1", "auditory-1"]},
            {"source": "direct_teaching", "observer": "owner"},
        )
        self.assertIsNone(self.knowledge.recall(f"learning:{lesson_id}"))

        confirmed = self.learning.confirm(lesson_id)
        self.assertEqual(confirmed["status"], "confirmed")
        memory = self.knowledge.recall(f"learning:{lesson_id}")
        self.assertEqual(memory["acquisition"], "learning_mode")
        self.assertEqual(memory["provenance"]["source"], "direct_teaching")

    def test_rejected_lesson_is_retained_but_not_added_to_knowledge(self):
        self.learning.activate(self.pin)
        lesson_id = self.learning.propose(
            {"observations": ["visual-2", "auditory-2"]}
        )
        rejected = self.learning.reject(lesson_id)
        self.assertEqual(rejected["status"], "rejected")
        self.assertEqual(self.learning.lesson(lesson_id)["status"], "rejected")
        self.assertIsNone(self.knowledge.recall(f"learning:{lesson_id}"))

    def test_pending_lessons_survive_deactivation_and_reactivation(self):
        self.learning.activate(self.pin)
        lesson_id = self.learning.propose({"observation": "experience-1"})
        self.learning.deactivate()
        self.assertEqual(self.learning.lesson(lesson_id)["status"], "pending")
        with self.assertRaises(PermissionError):
            self.learning.confirm(lesson_id)
        self.learning.activate(self.pin)
        self.learning.confirm(lesson_id)
        self.assertEqual(self.learning.lesson(lesson_id)["status"], "confirmed")

    def test_pin_change_requires_current_pin(self):
        with self.assertRaises(PermissionError):
            self.learning.configure_pin("987654321098")
        self.learning.configure_pin("987654321098", current_pin=self.pin)
        self.learning.deactivate()
        with self.assertRaises(PermissionError):
            self.learning.activate(self.pin)
        self.learning.activate("987654321098")

    def test_owner_activation_requires_trusted_authenticator(self):
        with self.assertRaises(PermissionError):
            self.learning.activate_as_owner()

        self.learning.shutdown()
        self.learning = LearningMode(
            database_path=self.database_path,
            owner_authenticator=lambda: True,
        )
        self.learning.activate_as_owner()
        self.assertEqual(
            self.learning.session["authorization_method"], "owner"
        )

    def test_rejected_lessons_survive_restart_without_becoming_knowledge(self):
        self.learning.activate(self.pin)
        lesson_id = self.learning.propose({"observation": "rejected-experience"})
        self.learning.reject(lesson_id)
        self.learning.shutdown()

        restored_knowledge = Knowledge()
        self.learning = LearningMode(
            knowledge=restored_knowledge,
            database_path=self.database_path,
        )
        self.assertEqual(self.learning.lesson(lesson_id)["status"], "rejected")
        self.assertIsNone(restored_knowledge.recall(f"learning:{lesson_id}"))

    def test_confirmed_lessons_restore_into_knowledge(self):
        self.learning.activate(self.pin)
        lesson_id = self.learning.propose({"observation": "experience-2"})
        self.learning.confirm(lesson_id)
        self.learning.shutdown()

        restored_knowledge = Knowledge()
        self.learning = LearningMode(
            knowledge=restored_knowledge,
            database_path=self.database_path,
        )
        self.assertEqual(
            restored_knowledge.recall(f"learning:{lesson_id}")["kind"],
            "confirmed_teaching",
        )


if __name__ == "__main__":
    unittest.main()
