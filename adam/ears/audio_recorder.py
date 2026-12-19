"""Continuous raw-audio capture for ADAM's auditory organ.

Audio is preserved as independent FLAC clips; speech recognition is a separate
interpretation stream and never substitutes for the recorded signal.
"""

# Audio clip contract and queue-based recording primitives.
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from queue import Queue
from threading import Thread
from uuid import uuid4


# Audio clip observation: metadata for one completed, durable FLAC recording.
@dataclass(frozen=True)
class AudioClipObservation:
    timestamp: str
    source: str
    file_path: str
    duration: float
    sample_rate: int
    channels: int


# Recorder: capture continuously and write fixed-length clips off the audio callback.
class AudioRecorder:
    """Record a named input source into timestamped FLAC clips."""

    def __init__(
        self,
        source: str,
        output_directory: str | Path,
        sample_rate: int = 48000,
        channels: int = 1,
        clip_seconds: int = 15,
        stream_factory=None,
    ):
        # Validate capture format and configure the independent recording stream.
        if not source:
            raise ValueError("source must be a non-empty audio device name")
        if sample_rate <= 0 or channels <= 0 or clip_seconds <= 0:
            raise ValueError("sample_rate, channels, and clip_seconds must be positive")
        self.source = source
        self.output_directory = Path(output_directory).expanduser()
        self.sample_rate = sample_rate
        self.channels = channels
        self.clip_seconds = clip_seconds
        self._clip_frames = sample_rate * clip_seconds
        self._stream_factory = stream_factory
        self._stream = None
        self._on_clip = None
        self._queue = Queue()
        self._writer = None
        self._frames = []
        self._buffered_frames = 0
        self._buffer_timestamp = None
        self.error = None

    # Capture callback: copy incoming samples quickly and enqueue complete clips.
    def _capture_callback(self, indata, frames, time_info, status):
        if status:
            self.error = RuntimeError(str(status))
        if self._buffer_timestamp is None:
            self._buffer_timestamp = datetime.now(timezone.utc)
        self._frames.append(indata.copy())
        self._buffered_frames += frames
        if self._buffered_frames < self._clip_frames:
            return

        import numpy as np

        combined = np.concatenate(self._frames, axis=0)
        clip = combined[:self._clip_frames]
        remainder = combined[self._clip_frames:]
        timestamp = self._buffer_timestamp.isoformat()
        self._queue.put((timestamp, clip.tobytes(), self._clip_frames))
        self._frames = [remainder] if len(remainder) else []
        self._buffered_frames = len(remainder)
        self._buffer_timestamp += timedelta(seconds=self.clip_seconds)
        if not self._buffered_frames:
            self._buffer_timestamp = None

    # Writer: persist queued samples as FLAC files and publish their metadata.
    def _write_loop(self):
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                return
            timestamp, audio_bytes, frame_count = item
            try:
                local_time = datetime.fromisoformat(timestamp).astimezone()
                directory = (
                    self.output_directory
                    / local_time.date().isoformat()
                    / f"{local_time.hour:02d}"
                )
                directory.mkdir(parents=True, exist_ok=True)
                clip_id = str(uuid4())
                path = directory / f"{clip_id}.flac"
                import numpy as np
                import soundfile as sf
                samples = np.frombuffer(audio_bytes, dtype=np.int16)
                samples = samples.reshape(-1, self.channels)
                sf.write(path, samples, self.sample_rate, format="FLAC", subtype="PCM_16")
                if self._on_clip is not None:
                    self._on_clip(
                        AudioClipObservation(
                            timestamp=timestamp,
                            source=self.source,
                            file_path=str(path),
                            duration=frame_count / self.sample_rate,
                            sample_rate=self.sample_rate,
                            channels=self.channels,
                        )
                    )
            except Exception as error:
                self.error = error
            finally:
                self._queue.task_done()

    # Startup: load sounddevice lazily and open the named input device.
    def start(self, on_clip):
        if self._stream is not None:
            raise RuntimeError("Audio recorder is already running")
        factory = self._stream_factory
        if factory is None:
            import sounddevice as sd
            factory = sd.InputStream

        self._on_clip = on_clip
        self._stream = factory(
            device=self.source,
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype="int16",
            callback=self._capture_callback,
        )
        self._writer = Thread(target=self._write_loop, name="adam-audio-writer", daemon=True)
        self._writer.start()
        try:
            self._stream.start()
        except Exception:
            self._stream.close()
            self._stream = None
            self._queue.put(None)
            self._writer.join(timeout=10)
            self._writer = None
            self._on_clip = None
            raise

    # Shutdown: stop capture, flush the final partial clip, then drain the writer.
    def stop(self):
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        if self._frames:
            import numpy as np

            remaining = np.concatenate(self._frames, axis=0)
            timestamp = (
                self._buffer_timestamp or datetime.now(timezone.utc)
            ).isoformat()
            self._queue.put((timestamp, remaining.tobytes(), len(remaining)))
        self._frames = []
        self._buffered_frames = 0
        self._buffer_timestamp = None
        if self._writer is not None:
            self._queue.put(None)
            self._writer.join(timeout=10)
            if self._writer.is_alive():
                self.error = RuntimeError("Audio writer did not stop within ten seconds")
            self._writer = None
        self._on_clip = None
