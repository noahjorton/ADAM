"""ADAM's Heart: the encompassing center of inner life."""

from pathlib import Path

from adam.heart.desire import DesireModule
from adam.heart.emotion import Emotion
from adam.heart.will import Will
from adam.mind.mind import Mind


class Heart:
    """Own the distinguishable faculties of Desire, Mind, Will, and Emotion.

    These faculties are not independent top-level organs or sequential stages.
    They are distinct activities within the encompassing inner center.
    """

    def __init__(
        self,
        visual_memory_path: str | Path = "~/.adam/memory/visual",
        auditory_memory_path: str | Path = "~/.adam/memory/auditory",
        legacy_visual_memory_path: str | Path = "~/.adam/visual_memory.sqlite3",
        legacy_auditory_memory_path: str | Path = "~/.adam/auditory_memory.sqlite3",
    ):
        self.initialized = False
        self.desire = DesireModule()
        self.mind = Mind(
            visual_memory_path=visual_memory_path,
            auditory_memory_path=auditory_memory_path,
            legacy_visual_memory_path=legacy_visual_memory_path,
            legacy_auditory_memory_path=legacy_auditory_memory_path,
        )
        self.will = Will()
        self.emotion = Emotion()
        self.faculties = {
            "desire": self.desire,
            "mind": self.mind,
            "will": self.will,
            "emotion": self.emotion,
        }

    def initialize(self):
        if self.initialized:
            return
        self.mind.initialize()
        self.initialized = True

    def shutdown(self):
        if not self.initialized:
            return
        self.mind.shutdown()
        self.initialized = False
