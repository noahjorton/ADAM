"""Tests for raw audio recording, speech transcription, and auditory memory."""

# Standard test tools and the two independent auditory memory paths.
import sqlite3
import tempfile
import unittest
import soundfile as sf
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

from adam.ears import Ears
from adam.ears.audio_recorder import AudioRecorder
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


# Ears: verify Moonshine configuration and completed transcript conversion.
class EarsTests(unittest.TestCase):
    def setUp(self):
        self.backend = FakeTranscriber()
        self.ears = Ears(transcriber_factory=lambda: self.backend, record_audio=False)

    def test_default_recording_chunk_is_one_minute(self):
        ears = Ears(transcriber_factory=lambda: FakeTranscriber())
        self.assertEqual(ears._recorder.clip_seconds, 60)
        recorder = AudioRecorder(source="mic_audio", output_directory="recordings")
        self.assertEqual(recorder.clip_seconds, 60)

    def test_uses_named_mic_audio_source_and_mono_capture(self):
        self.ears._create_transcriber()
        self.assertEqual(self.backend.handlers["device"], "mic_audio")
        self.assertEqual(self.backend.handlers["samplerate"], 48000)
        self.assertEqual(self.backend.handlers["channels"], 1)
        self.assertEqual(self.backend.handlers["language"], "en")

    def test_completed_line_becomes_transcript_observation(self):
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

    def test_partial_text_is_not_committed_as_a_transcript(self):
        self.ears._on_text("Hello")
        self.assertEqual(self.ears.current_text, "Hello")

    def test_finds_pre_staged_streaming_model_without_downloading(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            model_dir = Path(temp_dir) / "download.moonshine.ai" / "model" / "medium-streaming-en" / "version"
            model_dir.mkdir(parents=True)
            (model_dir / "streaming_config.json").write_text("{}")
            ears = Ears(model_root=temp_dir, record_audio=False)
            self.assertEqual(ears._find_model_path(), model_dir)

    def test_requires_model_to_be_staged_before_runtime(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            ears = Ears(model_root=temp_dir, record_audio=False)
            with self.assertRaises(FileNotFoundError):
                ears._find_model_path()

    def test_rejects_non_mono_input(self):
        with self.assertRaises(ValueError):
            Ears(channels=2)


# AudioRecorder: verify that original samples become a playable FLAC file.
class AudioRecorderTests(unittest.TestCase):
    def test_writes_audio_samples_to_a_wav_clip(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            clips = []
            recorder = AudioRecorder(
                source="mic_audio",
                output_directory=temp_dir,
                sample_rate=8000,
                channels=1,
                clip_seconds=1,
            )
            recorder._on_clip = clips.append
            recorder._queue.put(
                ("2026-12-18T12:00:00+00:00", b"\x00\x00" * 800, 800)
            )
            recorder._queue.put(None)
            recorder._write_loop()

            self.assertEqual(len(clips), 1)
            self.assertEqual(clips[0].duration, 0.1)
            self.assertTrue(clips[0].file_path.endswith(".flac"))
            self.assertTrue(Path(clips[0].file_path).is_file())
            samples, rate = sf.read(clips[0].file_path, dtype="int16")
            self.assertEqual(rate, 8000)
            self.assertEqual(samples.shape, (800,))


# AuditoryMemory: transcripts and original audio clips persist independently.
class AuditoryMemoryTests(unittest.TestCase):
    def test_transcripts_and_audio_clips_survive_restart_separately(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            database = Path(temp_dir) / "auditory"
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
            clip = SimpleNamespace(
                timestamp=first_time.isoformat(),
                source="mic_audio",
                file_path=str(database / "audio" / "sample.wav"),
                duration=15.0,
                sample_rate=48000,
                channels=1,
            )
            clip_id = memory.observe_audio_clip(clip)

            self.assertEqual(
                knowledge.memory_relationships[(first_id, second_id)],
                "same_audio_source_sequence",
            )
            memory.shutdown()

            first_file = database / f"{first_time.date().isoformat()}.sqlite3"
            second_file = database / f"{second_time.date().isoformat()}.sqlite3"
            self.assertTrue(first_file.is_file())
            self.assertTrue(second_file.is_file())
            with sqlite3.connect(first_file) as connection:
                self.assertEqual(
                    connection.execute("SELECT hour FROM transcripts").fetchone()[0],
                    23,
                )
                self.assertEqual(
                    connection.execute("SELECT COUNT(*) FROM audio_clips").fetchone()[0],
                    1,
                )
            with sqlite3.connect(second_file) as connection:
                self.assertEqual(
                    connection.execute("SELECT hour FROM transcripts").fetchone()[0],
                    0,
                )

            restored_knowledge = Knowledge()
            restored = AuditoryMemory(restored_knowledge, database)
            try:
                self.assertEqual(restored.transcripts("mic_audio"), [first_id, second_id])
                self.assertEqual(restored.audio_clips("mic_audio"), [clip_id])
                self.assertEqual(restored_knowledge.recall(first_id)["text"], "Hello.")
                self.assertEqual(restored_knowledge.recall(clip_id)["kind"], "audio_clip")
                self.assertEqual(
                    restored_knowledge.memory_relationships[(first_id, second_id)],
                    "same_audio_source_sequence",
                )
            finally:
                restored.shutdown()


    def test_migrates_existing_daily_transcript_table(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            database = Path(temp_dir) / "auditory"
            database.mkdir()
            day_file = database / "2026-12-18.sqlite3"
            first_id, second_id = "old-first", "old-second"
            with sqlite3.connect(day_file) as connection:
                connection.execute(
                    """
                    CREATE TABLE auditory_memories (
                        memory_id TEXT PRIMARY KEY,
                        source TEXT NOT NULL,
                        information TEXT NOT NULL,
                        recorded_at TEXT NOT NULL,
                        hour INTEGER NOT NULL
                    )
                    """
                )
                connection.execute(
                    """
                    CREATE TABLE auditory_memory_relationships (
                        first_memory_id TEXT NOT NULL,
                        second_memory_id TEXT NOT NULL,
                        relationship TEXT NOT NULL,
                        PRIMARY KEY (first_memory_id, second_memory_id)
                    )
                    """
                )
                connection.execute(
                    "INSERT INTO auditory_memories VALUES (?, ?, ?, ?, ?)",
                    (first_id, "mic_audio", '{"text":"Earlier words"}',
                     "2026-12-18T10:00:00-08:00", 10),
                )
                connection.execute(
                    "INSERT INTO auditory_memories VALUES (?, ?, ?, ?, ?)",
                    (second_id, "mic_audio", '{"text":"Later words"}',
                     "2026-12-18T10:01:00-08:00", 10),
                )
                connection.execute(
                    "INSERT INTO auditory_memory_relationships VALUES (?, ?, ?)",
                    (first_id, second_id, "same_audio_source_sequence"),
                )

            knowledge = Knowledge()
            memory = AuditoryMemory(knowledge, database)
            try:
                self.assertEqual(
                    memory.transcripts("mic_audio"), [first_id, second_id]
                )
                self.assertEqual(
                    knowledge.recall(first_id)["text"], "Earlier words"
                )
                self.assertEqual(
                    knowledge.memory_relationships[(first_id, second_id)],
                    "same_audio_source_sequence",
                )
                with sqlite3.connect(day_file) as connection:
                    self.assertEqual(
                        connection.execute("SELECT COUNT(*) FROM transcripts").fetchone()[0],
                        2,
                    )
            finally:
                memory.shutdown()


if __name__ == "__main__":
    unittest.main()
