"""ADAM's Mind: owns cognitive faculties, not sensory organs."""

# Cognitive faculties are assembled here and exposed through one registry.
from pathlib import Path

from adam.mind.knowledge.knowledge import Knowledge
from adam.mind.memory.visual_memory import VisualMemory
from adam.mind.memory.auditory_memory import AuditoryMemory


class Mind:
    """Coordinate faculties and provide their shared knowledge context."""

    def __init__(
        self,
        visual_memory_path: str | Path = "~/.adam/memory/visual",
        auditory_memory_path: str | Path = "~/.adam/memory/auditory",
        legacy_visual_memory_path: str | Path = "~/.adam/visual_memory.sqlite3",
        legacy_auditory_memory_path: str | Path = "~/.adam/auditory_memory.sqlite3",
    ):
        # Lifecycle state and named faculty registry.
        self.initialized = False
        self.faculties = {}

        # Each sensory stream has its own daily-file directory and legacy source.
        self.knowledge = None
        self.visual_memory_path = visual_memory_path
        self.auditory_memory_path = auditory_memory_path
        self.legacy_visual_memory_path = legacy_visual_memory_path
        self.legacy_auditory_memory_path = legacy_auditory_memory_path

    # Faculty registration: prevent accidental replacement of an organ/faculty.
    def register_faculty(self, name, faculty):
        if name in self.faculties:
            raise ValueError(f"Faculty already registered: {name}")
        self.faculties[name] = faculty

    # Startup: create shared Knowledge before restoring each sensory memory stream.
    def initialize(self):
        if self.initialized:
            return

        self.knowledge = Knowledge()
        visual_memory = VisualMemory(
            knowledge=self.knowledge,
            database_path=self.visual_memory_path,
            legacy_database_path=self.legacy_visual_memory_path,
        )
        self.register_faculty("knowledge", self.knowledge)
        self.register_faculty("memory", visual_memory)

        # Auditory episodes remain separate while sharing the same Knowledge graph.
        auditory_memory = AuditoryMemory(
            knowledge=self.knowledge,
            database_path=self.auditory_memory_path,
            legacy_database_path=self.legacy_auditory_memory_path,
        )
        self.register_faculty("auditory_memory", auditory_memory)

        self.initialized = True
        print("Mind initialized.")

    # Shutdown: close resources owned by faculties, then clear lifecycle state.
    def shutdown(self):
        for faculty in reversed(list(self.faculties.values())):
            if hasattr(faculty, "shutdown"):
                faculty.shutdown()
        self.faculties.clear()
        self.knowledge = None
        self.initialized = False
        print("Mind shut down.")
