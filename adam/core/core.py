"""ADAM's runtime coordinator.

The core starts and stops Heart and independent sensory organs. Heart owns
ADAM's inner faculties; Eyes and Ears remain independent sensory organs.
"""

from pathlib import Path
from threading import Thread

from adam.eyes import Eyes
from adam.ears import Ears
from adam.heart import Heart
from adam.learning import LearningMode


class ADAMCore:
    """Own system lifecycle and connect sensory organs to Heart."""

    def __init__(
        self,
        camera="/dev/video10",
        enable_eyes: bool = True,
        visual_memory_path: str | Path = "~/.adam/memory/visual",
        eyes=None,
        audio_device: str = "mic_audio",
        enable_ears: bool = True,
        auditory_memory_path: str | Path = "~/.adam/memory/auditory",
        ears=None,
        legacy_visual_memory_path: str | Path = "~/.adam/visual_memory.sqlite3",
        legacy_auditory_memory_path: str | Path = "~/.adam/auditory_memory.sqlite3",
        learning_memory_path: str | Path = "memory/learning/learning.sqlite3",
        owner_authenticator=None,
    ):
        self.camera = camera
        self.enable_eyes = enable_eyes
        self.audio_device = audio_device
        self.auditory_memory_path = Path(auditory_memory_path).expanduser()
        self.enable_ears = enable_ears
        self.learning_memory_path = Path(learning_memory_path).expanduser()
        self.owner_authenticator = owner_authenticator
        self.initialized = False
        self.components = {}
        self.organ_errors = {}
        self._eyes_worker = None
        self._ears_worker = None
        self._provided_eyes = eyes
        self._provided_ears = ears

        # Heart is the parent of Desire, Mind, Will, and Emotion.
        self.components["heart"] = Heart(
            visual_memory_path=visual_memory_path,
            auditory_memory_path=auditory_memory_path,
            legacy_visual_memory_path=legacy_visual_memory_path,
            legacy_auditory_memory_path=legacy_auditory_memory_path,
        )

    def initialize(self):
        if self.initialized:
            return

        heart = self.components["heart"]
        heart.initialize()
        self.components["learning_mode"] = LearningMode(
            knowledge=heart.mind.knowledge,
            database_path=self.learning_memory_path,
            owner_authenticator=self.owner_authenticator,
        )

        if self.enable_eyes:
            try:
                eyes = self._provided_eyes or Eyes(source=f"camera_{self.camera}")
                self.components["eyes"] = eyes
                visual_memory = heart.mind.faculties["memory"]
                self._eyes_worker = Thread(
                    target=self._run_eyes,
                    args=(eyes, visual_memory.observe),
                    name="adam-eyes",
                    daemon=True,
                )
                self._eyes_worker.start()
            except Exception as error:
                self.organ_errors["eyes"] = error
                print(f"Eyes unavailable: {error}")

        if self.enable_ears:
            try:
                ears = self._provided_ears or Ears(
                    source=self.audio_device,
                    recording_directory=self.auditory_memory_path / "audio",
                )
                self.components["ears"] = ears
                auditory_memory = heart.mind.faculties["auditory_memory"]
                self._ears_worker = Thread(
                    target=self._run_ears,
                    args=(ears, auditory_memory.observe, auditory_memory.observe_audio_clip),
                    name="adam-ears",
                    daemon=True,
                )
                self._ears_worker.start()
            except Exception as error:
                self.organ_errors["ears"] = error
                print(f"Ears unavailable: {error}")

        self.initialized = True
        print("ADAM initialized.")

    def _run_eyes(self, eyes, on_observation):
        try:
            eyes.run(on_observation, camera=self.camera)
        except Exception as error:
            self.organ_errors["eyes"] = error
            print(f"Eyes stopped: {error}")

    def _run_ears(self, ears, on_observation, on_audio_clip):
        try:
            ears.run(on_observation, on_audio_clip)
        except Exception as error:
            self.organ_errors["ears"] = error
            print(f"Ears stopped: {error}")

    def shutdown(self):
        eyes = self.components.get("eyes")
        ears = self.components.get("ears")
        if eyes is not None:
            eyes.stop()
        if ears is not None:
            ears.stop()

        if self._eyes_worker is not None:
            self._eyes_worker.join(timeout=5)
            if self._eyes_worker.is_alive():
                self.organ_errors["eyes_shutdown"] = RuntimeError(
                    "Eyes worker did not stop within five seconds."
                )

        if self._ears_worker is not None:
            self._ears_worker.join(timeout=5)
            if self._ears_worker.is_alive():
                self.organ_errors["ears_shutdown"] = RuntimeError(
                    "Ears worker did not stop within five seconds."
                )

        if eyes is not None:
            eyes.shutdown()
        if ears is not None:
            ears.shutdown()

        learning_mode = self.components.get("learning_mode")
        if learning_mode is not None:
            learning_mode.shutdown()
            self.components.pop("learning_mode", None)

        heart = self.components.get("heart")
        if heart is not None:
            heart.shutdown()

        self.components.pop("eyes", None)
        self.components.pop("ears", None)
        self._eyes_worker = None
        self._ears_worker = None
        self.initialized = False
        print("ADAM shut down.")
