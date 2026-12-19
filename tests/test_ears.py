"""Tests for Ears and its durable auditory-memory bridge."""

# Test utilities and the organ/memory contracts.
import sqlite3
import tempfile
from datetime import datetime, timedelta
import unittest
from pathlib import Path
from types import SimpleNamespace

from adam.ears import Ears
from adam.mind.knowledge.knowledge import Knowledge
from adam.mind.memory.auditory_memory import AuditoryMemory


# Fake Moonshine backend: exercise callbacks without audio hardware or models.
class FakeTranscriber:
    def __init__(self):
        self.handlers = {}
        self.calls = []
        self.closed = False

    def _set(self, name, value):
        self.handlers[name] = value
        return self

    def language(self, value):
        return self._set("language", value)

    def device(self, value):
        return self._set("device", value)

    def samplerate(self, value):
        return self._set("samplerate", value)

    def channels(self, value):
        return self._set("channels", value)

    def on_text(self, callback):
        return self._set("on_text", callback)

    def on_line(self, callback):
        return self._set("on_line", callback)

    def on_error(self, callback):
        return self._set("on_error", callback)

    def load(self):
        self.calls.append("load")

    def start(self):
        self.calls.append("start")

    def stop(self):
        self.calls.append("stop")

    def close(self):
        self.closed = True


# Ears: verify configuration and conversion of completed Moonshine lines.
class EarsTests(unittest.TestCase):
    def setUp(self):
        self.backend = FakeTranscriber()
        self.ears = Ears(transcriber_factory=lambda: self.backend)

    def test_uses_named_mic_audio_source_and_mono_capture(self):
        self.ears._create_transcriber()
        self.assertEqual(self.backend.handlers["device"], "mic_audio")
        self.assertEqual(self.backend.handlers["samplerate"], 48000)
        self.assertEqual(self.backend.handlers["channels"], 1)
        self.assertEqual(self.backend.handlers["language"], "en")

    def test_completed_line_becomes_speech_observation(self):
        observations = []
        self.ears._on_observation = observations.append
        self.ears._create_transcriber()
        self.backend.handlers["on_line"](
            SimpleNamespace(
                text="Hello ADAM.",
                line_id=42,
                start_time=1.25,
                duration=0.8,
            )
        )

        self.assertEqual(len(observations), 1)
        self.assertEqual(observations[0].text, "Hello ADAM.")
        self.assertEqual(observations[0].line_id, "42")
        self.assertEqual(observations[0].start_time, 1.25)
        self.assertEqual(observations[0].duration, 0.8)
        self.assertTrue(observations[0].complete)

    def test_partial_text_is_not_committed_as_an_observation(self):
        self.ears._on_text("Hello")
        self.assertEqual(self.ears.current_text, "Hello")

    def test_finds_pre_staged_streaming_model_without_downloading(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            model_dir = Path(temp_dir) / "download.moonshine.ai" / "model" / "medium-streaming-en" / "version"
            model_dir.mkdir(parents=True)
            (model_dir / "streaming_config.json").write_text("{}")
            ears = Ears(model_root=temp_dir)
            self.assertEqual(ears._find_model_path(), model_dir)

    def test_requires_model_to_be_staged_before_runtime(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            ears = Ears(model_root=temp_dir)
            with self.assertRaises(FileNotFoundError):
                ears._find_model_path()

    def test_rejects_non_mono_input(self):
        with self.assertRaises(ValueError):
            Ears(channels=2)


# AuditoryMemory: persist speech events and restore them into shared Knowledge.
class AuditoryMemoryTests(unittest.TestCase):
    def test_speech_memories_survive_restart_and_are_linked(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            database = Path(temp_dir) / "auditory.sqlite3"
            knowledge = Knowledge()
            memory = AuditoryMemory(knowledge, database)
            local_now = datetime.now().astimezone()
            first_time = local_now.replace(hour=23, minute=59, second=0, microsecond=0)
            second_time = first_time + timedelta(minutes=2)
            first = SimpleNamespace(
                timestamp=first_time.isoformat(),
                source="mic_audio",
                text="Hello.",
                line_id="1",
                start_time=0.0,
                duration=0.5,
                complete=True,
            )
            second = SimpleNamespace(
                timestamp=second_time.isoformat(),
                source="mic_audio",
                text="How are you?",
                line_id="2",
                start_time=2.0,
                duration=0.7,
                complete=True,
            )
            first_id = memory.observe(first)
            second_id = memory.observe(second)
            self.assertEqual(
                knowledge.memory_relationships[(first_id, second_id)],
                "same_audio_source_sequence",
            )
            memory.shutdown()

            first_file = Path(temp_dir) / "auditory.sqlite3" / f"{first_time.date().isoformat()}.sqlite3"
            second_file = Path(temp_dir) / "auditory.sqlite3" / f"{second_time.date().isoformat()}.sqlite3"
            self.assertTrue(first_file.is_file())
            self.assertTrue(second_file.is_file())
            with sqlite3.connect(first_file) as connection:
                self.assertEqual(
                    connection.execute("SELECT hour FROM auditory_memories").fetchone()[0],
                    23,
                )
            with sqlite3.connect(second_file) as connection:
                self.assertEqual(
                    connection.execute("SELECT hour FROM auditory_memories").fetchone()[0],
                    0,
                )

            restored_knowledge = Knowledge()
            restored = AuditoryMemory(restored_knowledge, database)
            try:
                self.assertEqual(
                    restored.observations("mic_audio"),
                    [first_id, second_id],
                )
                self.assertEqual(
                    restored_knowledge.recall(first_id)["text"], "Hello."
                )
                self.assertEqual(
                    restored_knowledge.memory_relationships[
                        (first_id, second_id)
                    ],
                    "same_audio_source_sequence",
                )
            finally:
                restored.shutdown()


if __name__ == "__main__":
    unittest.main()
