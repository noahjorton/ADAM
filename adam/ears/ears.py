"""ADAM's auditory organ.

Ears captures audio from a selected input device and converts completed speech
segments into observations. It does not own memory, reasoning, or identity.
"""

# Data contracts and lifecycle primitives for continuous audio perception.
from dataclasses import dataclass
from datetime import datetime, timezone
from threading import Event
from typing import Callable


# Speech observation: one completed utterance with its audio-relative timing.
@dataclass(frozen=True)
class SpeechObservation:
    timestamp: str
    source: str
    text: str
    line_id: str | None
    start_time: float
    duration: float
    complete: bool = True


# Auditory organ: capture and transcription stay outside Mind.
class Ears:
    """Listen continuously and publish completed speech observations."""

    def __init__(
        self,
        source: str = "mic_audio",
        language: str = "en",
        sample_rate: int = 48000,
        channels: int = 1,
        transcriber_factory=None,
    ):
        # Input configuration and injectable backend for hardware-free tests.
        if not source:
            raise ValueError("source must be a non-empty audio device name")
        if not language:
            raise ValueError("language must be a non-empty language code")
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if channels != 1:
            raise ValueError("Moonshine speech input must be mono")

        self.source = source
        self.language = language
        self.sample_rate = sample_rate
        self.channels = channels
        self._transcriber_factory = transcriber_factory
        self._transcriber = None
        self._on_observation = None
        self._stop_event = Event()
        self.ready = Event()
        self.current_text = ""
        self.error = None

    # Backend construction: bind Moonshine to the isolated OBS audio source.
    def _create_transcriber(self):
        factory = self._transcriber_factory
        if factory is None:
            from moonshine_voice import MicTranscriber
            factory = MicTranscriber

        transcriber = factory()
        transcriber.language(self.language)
        transcriber.device(self.source)
        transcriber.samplerate(self.sample_rate)
        transcriber.channels(self.channels)
        transcriber.on_text(self._on_text)
        transcriber.on_line(self._on_line)
        transcriber.on_error(self._on_error)
        return transcriber

    # Live transcription: partial text is transient; completed lines become events.
    def _on_text(self, text):
        self.current_text = str(text)

    def _on_line(self, line):
        text = str(getattr(line, "text", "")).strip()
        if not text or self._on_observation is None:
            return

        observation = SpeechObservation(
            timestamp=datetime.now(timezone.utc).isoformat(),
            source=self.source,
            text=text,
            line_id=(
                str(line.id) if getattr(line, "id", None) is not None else None
            ),
            start_time=float(getattr(line, "start_time", 0.0)),
            duration=float(getattr(line, "duration", 0.0)),
        )
        try:
            self._on_observation(observation)
        except Exception as error:
            self.error = error

    # Error boundary: retain backend errors for the runtime supervisor.
    def _on_error(self, error):
        self.error = error

    # Acquisition loop: load the model, open the selected source, and listen.
    def run(self, on_observation: Callable[[SpeechObservation], None]):
        """Listen until stop() is called; publish each completed speech segment."""
        self._stop_event.clear()
        self._on_observation = on_observation
        self.current_text = ""
        self.error = None
        self._transcriber = self._create_transcriber()

        try:
            # First launch downloads the English model; later launches use cache.
            self._transcriber.load()
            if self._stop_event.is_set():
                return

            self._transcriber.start()
            self.ready.set()
            self._stop_event.wait()
        finally:
            self.ready.clear()
            if self._transcriber is not None:
                try:
                    self._transcriber.stop()
                except Exception:
                    pass

    # Lifecycle controls: signal the listening loop and release model resources.
    def stop(self):
        self._stop_event.set()

    def shutdown(self):
        self.stop()
        if self._transcriber is not None:
            self._transcriber.close()
            self._transcriber = None
        self._on_observation = None
