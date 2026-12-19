"""ADAM's Heart: the encompassing center of inner life."""

from pathlib import Path

from adam.heart.desire import DesireModule
from adam.mind.mind import Mind


class Heart:
    """Own the inner faculties of Desire and Mind, with room for Will and Emotion.

    Desire, Mind, Will, and Emotion are distinguishable faculties within Heart,
    not independent top-level organs or sequential stages. Will and Emotion
    remain architectural areas to implement; this class does not invent their
    behavior prematurely.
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
