"""Tests for Desire as a faculty within Heart."""

import unittest

from adam.heart import DesireModule


class DesireModuleTests(unittest.TestCase):
    def test_forms_and_releases_desires(self):
        desire = DesireModule()
        wanted = object()

        first = desire.form(wanted)
        self.assertIs(first.object, wanted)
        self.assertEqual(desire.active(), (first,))
        self.assertTrue(desire.release(first.id))
        self.assertEqual(desire.active(), ())
        self.assertFalse(desire.release(first.id))

    def test_core_owns_desire_through_heart(self):
        import tempfile
        from pathlib import Path
        from adam.core.core import ADAMCore

        with tempfile.TemporaryDirectory() as temp_dir:
            core = ADAMCore(
                enable_eyes=False,
                enable_ears=False,
                visual_memory_path=Path(temp_dir) / "visual",
                auditory_memory_path=Path(temp_dir) / "auditory",
                legacy_visual_memory_path=None,
                legacy_auditory_memory_path=None,
            )
            self.assertIsInstance(core.components["heart"].desire, DesireModule)
            self.assertEqual(
                set(core.components["heart"].faculties),
                {"desire", "mind", "will", "emotion"},
            )
            self.assertNotIn("desire", core.components)
            self.assertNotIn("mind", core.components)

    def test_multiple_desires_remain_distinct(self):
        desire = DesireModule()
        first = desire.form("first")
        second = desire.form("second")

        self.assertNotEqual(first.id, second.id)
        self.assertEqual(desire.active(), (first, second))


if __name__ == "__main__":
    unittest.main()
