"""Runtime integration tests for ADAMCore and Heart."""

# Standard test utilities and runtime components.
import importlib
import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path

from adam.core.core import ADAMCore
from adam.ears import SpeechObservation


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


# Fake auditory organ: expose its callback without opening an audio device.
class FakeEars:
    def __init__(self):
        from threading import Event
        self.callback = None
        self.ready = Event()
        self.stopped = False
        self.closed = False

    def run(self, on_observation, on_audio_clip=None):
        self.callback = on_observation
        self.audio_callback = on_audio_clip
        self.ready.set()

    def stop(self):
        self.stopped = True

    def shutdown(self):
        self.closed = True


# Runtime lifecycle: Heart initializes before organs and closes after them.
class RuntimeTests(unittest.TestCase):
    def test_core_connects_eyes_to_durable_visual_memory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            eyes = FakeEyes()
            core = ADAMCore(
                camera=7,
                visual_memory_path=Path(temp_dir) / "memory.sqlite3",
                auditory_memory_path=Path(temp_dir) / "auditory.sqlite3",
                enable_ears=False,
                eyes=eyes,
                legacy_visual_memory_path=None,
                legacy_auditory_memory_path=None,
            )
            core.initialize()
            try:
                self.assertTrue(core.initialized)
                self.assertEqual(eyes.camera, 7)
                self.assertIsNotNone(eyes.callback)
                self.assertIn("knowledge", core.components["heart"].mind.faculties)
                self.assertIn("memory", core.components["heart"].mind.faculties)
                self.assertIn("heart", core.components)
                self.assertIn("learning_mode", core.components)
                self.assertFalse(core.components["learning_mode"].active)
            finally:
                core.shutdown()

            self.assertTrue(eyes.stopped)
            self.assertTrue(eyes.closed)
            self.assertFalse(core.initialized)

    def test_core_connects_ears_to_durable_auditory_memory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            ears = FakeEars()
            core = ADAMCore(
                enable_eyes=False,
                auditory_memory_path=Path(temp_dir) / "auditory.sqlite3",
                ears=ears,
                legacy_visual_memory_path=None,
                legacy_auditory_memory_path=None,
            )
            core.initialize()
            try:
                self.assertTrue(ears.ready.wait(timeout=1))
                self.assertIn("auditory_memory", core.components["heart"].mind.faculties)
                observation = SpeechObservation(
                    timestamp="2026-12-18T12:00:00+00:00",
                    source="mic_audio",
                    text="Hello ADAM.",
                    line_id="line-1",
                    start_time=0.0,
                    duration=0.8,
                )
                memory_id = ears.callback(observation)
                # The callback persists the event in the same Knowledge graph.
                memory = core.components["heart"].mind.faculties["auditory_memory"]
                self.assertEqual(
                    memory.knowledge.recall(memory_id)["text"],
                    "Hello ADAM.",
                )
                self.assertIsNotNone(ears.audio_callback)
                clip_id = ears.audio_callback(
                    SimpleNamespace(
                        timestamp="2026-12-18T12:00:01+00:00",
                        source="mic_audio",
                        file_path="/tmp/test-audio.wav",
                        duration=1.0,
                        sample_rate=48000,
                        channels=1,
                    )
                )
                self.assertEqual(
                    memory.knowledge.recall(clip_id)["kind"],
                    "audio_clip",
                )
            finally:
                core.shutdown()

            self.assertTrue(ears.stopped)
            self.assertTrue(ears.closed)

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
                auditory_memory_path=Path(temp_dir) / "auditory.sqlite3",
                enable_ears=False,
                legacy_visual_memory_path=None,
                legacy_auditory_memory_path=None,
            )
            core.initialize()
            try:
                self.assertTrue(core.initialized)
                self.assertNotIn("eyes", core.components)
                self.assertIn("heart", core.components)
            finally:
                core.shutdown()


if __name__ == "__main__":
    unittest.main()
