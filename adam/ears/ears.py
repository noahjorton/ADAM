"""ADAM's auditory organ.

Ears captures raw audio and independently derives completed speech transcripts.
The two outputs remain distinct sensory observations.
"""

# Speech contracts, recording integration, and continuous organ lifecycle.
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import Event, RLock
from typing import Callable

from adam.ears.audio_recorder import AudioRecorder


# Speech observation: one completed utterance interpreted from the audio stream.
@dataclass(frozen=True)
class SpeechObservation:
    timestamp: str
    source: str
    text: str
    line_id: str | None
    start_time: float
    duration: float
    complete: bool = True


# Auditory organ: preserve raw sound while Moonshine independently transcribes it.
class Ears:
    """Listen continuously, record audio clips, and publish completed transcripts."""

    def __init__(
        self,
        source: str = "mic_audio",
        language: str = "en",
        sample_rate: int = 48000,
        channels: int = 1,
        transcriber_factory=None,
        model_root: str | Path = "~/.adam/models/moonshine",
        recording_directory: str | Path = "~/.adam/memory/auditory/audio",
        record_audio: bool = True,
        clip_seconds: int = 15,
        recorder_factory=None,
    ):
        # Input configuration and injectable backends for hardware-free tests.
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
        self.model_root = Path(model_root).expanduser()
        self.record_audio = record_audio
        recorder_type = recorder_factory or AudioRecorder
        self._recorder = (
            recorder_type(
                source=source,
                output_directory=recording_directory,
                sample_rate=sample_rate,
                channels=channels,
                clip_seconds=clip_seconds,
            )
            if record_audio else None
        )
        self._transcriber_lock = RLock()
        self._transcriber = None
        self._on_observation = None
        self._on_audio_clip = None
        self._stop_event = Event()
        self.ready = Event()
        self.current_text = ""
        self.error = None

    # Model resolution: require pre-staged streaming weights; never download at runtime.
    def _find_model_path(self) -> Path:
        model_configs = list(self.model_root.rglob("streaming_config.json"))
        if not model_configs:
            raise FileNotFoundError(
                "Moonshine model is not staged. Run "
                "'python -m moonshine_voice.download --stt --language en "
                "--root ~/.adam/models/moonshine' before starting ADAM."
            )
        if len(model_configs) > 1:
            raise RuntimeError(
                f"Multiple Moonshine streaming models found under {self.model_root}; "
                "keep one model in this directory."
            )
        return model_configs[0].parent

    # Backend construction: bind Moonshine to the selected audio input source.
    def _create_transcriber(self):
        factory = self._transcriber_factory
        model_path = None
        if factory is None:
            from moonshine_voice import MicTranscriber
            factory = MicTranscriber
            model_path = self._find_model_path()

        transcriber = factory()
        transcriber.language(self.language)
        if model_path is not None:
            transcriber.models_from(str(model_path))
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

        line_id = getattr(line, "line_id", getattr(line, "id", None))
        observation = SpeechObservation(
            timestamp=datetime.now(timezone.utc).isoformat(),
            source=self.source,
            text=text,
            line_id=str(line_id) if line_id is not None else None,
            start_time=float(getattr(line, "start_time", 0.0)),
            duration=float(getattr(line, "duration", 0.0)),
        )
        try:
            self._on_observation(observation)
        except Exception as error:
            self.error = error

    # Recording callback: send saved WAV clip metadata to auditory memory.
    def _on_audio_clip(self, clip):
        if self._on_audio_clip is None:
            return
        try:
            self._on_audio_clip(clip)
        except Exception as error:
            self.error = error

    # Error boundary: retain backend errors for the runtime supervisor.
    def _on_error(self, error):
        self.error = error

    # Acquisition loop: raw recording and speech recognition run independently.
    def run(
        self,
        on_observation: Callable[[SpeechObservation], None],
        on_audio_clip: Callable | None = None,
    ):
        """Listen until stopped, publishing recordings and completed transcripts."""
        self._stop_event.clear()
        self._on_observation = on_observation
        self._on_audio_clip = on_audio_clip
        self.current_text = ""
        self.error = None
        self._transcriber = self._create_transcriber()

        try:
            # Start raw capture separately; its WAV files are not derived from text.
            if self._recorder is not None:
                self._recorder.start(self._on_audio_clip)
            # Model files are already staged; load() does not need network access.
            with self._transcriber_lock:
                self._transcriber.load()
                if self._stop_event.is_set():
                    return
                self._transcriber.start()
                self.ready.set()
            self._stop_event.wait()
        finally:
            self.ready.clear()
            with self._transcriber_lock:
                if self._transcriber is not None:
                    try:
                        self._transcriber.stop()
                    except Exception:
                        pass
            if self._recorder is not None:
                self._recorder.stop()
                if self._recorder.error is not None:
                    self.error = self._recorder.error

    # Lifecycle controls: stop capture and close the recognition backend.
    def stop(self):
        self._stop_event.set()

    def shutdown(self):
        self.stop()
        if self._recorder is not None:
            self._recorder.stop()
        with self._transcriber_lock:
            if self._transcriber is not None:
                self._transcriber.close()
                self._transcriber = None
        self._on_observation = None
        self._on_audio_clip = None
