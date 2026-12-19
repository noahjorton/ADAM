"""Runtime integration tests for ADAMCore and Mind."""

# Standard test utilities and runtime components.
import importlib
import tempfile
import unittest
from pathlib import Path

from adam.core.core import ADAMCore


# Fake organ: prove the runtime wires the observation callback without hardware.
class FakeEyes:
    def __init__(self):
        self.callback = None
        self.camera = None
        self.stopped = False
        self.closed = False

    def run(self, on_observation, camera=0):
        self.callback = on_observation
        self.camera = camera

    def stop(self):
        self.stopped = True

    def shutdown(self):
        self.closed = True


# Runtime lifecycle: Mind initializes before Eyes and closes after it.
class RuntimeTests(unittest.TestCase):
    def test_core_connects_eyes_to_durable_visual_memory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            eyes = FakeEyes()
            core = ADAMCore(
                camera=7,
                visual_memory_path=Path(temp_dir) / "memory.sqlite3",
                eyes=eyes,
            )
            core.initialize()
            try:
                self.assertTrue(core.initialized)
                self.assertEqual(eyes.camera, 7)
                self.assertIsNotNone(eyes.callback)
                self.assertIn("knowledge", core.components["mind"].faculties)
                self.assertIn("memory", core.components["mind"].faculties)
            finally:
                core.shutdown()

            self.assertTrue(eyes.stopped)
            self.assertTrue(eyes.closed)
            self.assertFalse(core.initialized)

    def test_perception_experiments_are_safe_to_import(self):
        for module_name in (
            "adam.mind.perception.perception",
            "adam.mind.perception.mirror",
            "adam.mind.perception.face_recognition_demo",
        ):
            with self.subTest(module=module_name):
                self.assertIsNotNone(importlib.import_module(module_name))

    def test_core_can_run_without_eyes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            core = ADAMCore(
                enable_eyes=False,
                visual_memory_path=Path(temp_dir) / "memory.sqlite3",
            )
            core.initialize()
            try:
                self.assertTrue(core.initialized)
                self.assertNotIn("eyes", core.components)
            finally:
                core.shutdown()


if __name__ == "__main__":
    unittest.main()
