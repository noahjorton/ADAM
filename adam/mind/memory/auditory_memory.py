"""Durable bridge from Ears speech observations into ADAM's Knowledge.

AuditoryMemory stores completed speech experiences and restores them into the
existing Knowledge object. It records what was heard, not who spoke it.
"""

# Persistence and synchronization utilities for auditory episodes.
import json
import sqlite3
from pathlib import Path
from threading import RLock
from uuid import uuid4

# Reuse Mind's existing knowledge representation.
from adam.mind.knowledge.knowledge import Knowledge


# Auditory memory: persist completed speech observations.
class AuditoryMemory:
    """Persist speech experiences while exposing them through Knowledge."""

    def __init__(
        self,
        knowledge: Knowledge | None = None,
        database_path: str | Path = "~/.adam/auditory_memory.sqlite3",
    ):
        # Shared cognitive store and durable backing database.
        self.knowledge = knowledge if knowledge is not None else Knowledge()
        self.database_path = Path(database_path).expanduser()
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()
        self.connection = sqlite3.connect(
            self.database_path,
            check_same_thread=False,
        )

        # One durable record per completed utterance.
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS auditory_memories (
                memory_id TEXT PRIMARY KEY,
                source TEXT NOT NULL,
                information TEXT NOT NULL,
                recorded_at TEXT NOT NULL
            )
            """
        )
        self.connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_auditory_memories_source
            ON auditory_memories(source, recorded_at)
            """
        )
        self.connection.commit()

        # Restore prior speech experiences into the shared Knowledge store.
        self._last_memory_by_source: dict[str, str] = {}
        self._memory_ids_by_source: dict[str, list[str]] = {}
        self._restore()

    # Persistence hydration: rebuild auditory memories and source chronology.
    def _restore(self):
        with self._lock:
            rows = self.connection.execute(
                """
                SELECT memory_id, source, information
                FROM auditory_memories ORDER BY recorded_at, rowid
                """
            ).fetchall()

            for memory_id, source, encoded_information in rows:
                information = json.loads(encoded_information)
                self.knowledge.remember(memory_id, information)
                previous = self._last_memory_by_source.get(source)
                if previous is not None:
                    self.knowledge.relate_memories(
                        previous, memory_id, "same_audio_source_sequence"
                    )
                self._last_memory_by_source[source] = memory_id
                self._memory_ids_by_source.setdefault(source, []).append(memory_id)

    # Observation ingestion: save a completed utterance and update Knowledge.
    def observe(self, observation) -> str:
        """Persist one completed speech observation and link its sequence."""
        memory_id = str(uuid4())
        information = {
            "kind": "speech_observation",
            "timestamp": observation.timestamp,
            "source": observation.source,
            "text": observation.text,
            "line_id": observation.line_id,
            "start_time": float(observation.start_time),
            "duration": float(observation.duration),
            "complete": bool(observation.complete),
        }
        encoded_information = json.dumps(
            information, separators=(",", ":"), sort_keys=True
        )

        with self._lock:
            previous_memory_id = self._last_memory_by_source.get(
                observation.source
            )

            # Commit the speech event before changing the in-memory view.
            with self.connection:
                self.connection.execute(
                    """
                    INSERT INTO auditory_memories
                        (memory_id, source, information, recorded_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        memory_id,
                        observation.source,
                        encoded_information,
                        observation.timestamp,
                    ),
                )

            # Keep Knowledge synchronized and connect sequential utterances.
            self.knowledge.remember(memory_id, information)
            if previous_memory_id is not None:
                self.knowledge.relate_memories(
                    previous_memory_id,
                    memory_id,
                    "same_audio_source_sequence",
                )
            self._last_memory_by_source[observation.source] = memory_id
            self._memory_ids_by_source.setdefault(
                observation.source, []
            ).append(memory_id)

        return memory_id

    # Retrieval: list speech memory IDs captured from one audio source.
    def observations(self, source: str) -> list[str]:
        with self._lock:
            return list(self._memory_ids_by_source.get(source, ()))

    # Lifecycle: close the database when Mind shuts down.
    def shutdown(self):
        with self._lock:
            self.connection.close()
