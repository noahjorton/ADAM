"""Durable bridge from Eyes observations into ADAM's Knowledge memory.

VisualMemory persists episodic observations and their relationships in SQLite,
then restores them into the existing Knowledge object at startup. It does not
create beliefs or claim that a face embedding proves a real-world identity.
"""

# Standard-library imports: persistence, serialization, synchronization, IDs.
import json
import sqlite3
from pathlib import Path
from threading import RLock
from uuid import uuid4

# ADAM's existing knowledge representation remains the in-memory interface.
from adam.mind.knowledge.knowledge import Knowledge


class VisualMemory:
    """Persist visual encounters while exposing them through Knowledge."""

    def __init__(
        self,
        knowledge: Knowledge | None = None,
        database_path: str | Path = "~/.adam/visual_memory.sqlite3",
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

        # Durable tables: one row per observation and one link per encounter pair.
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS visual_memories (
                memory_id TEXT PRIMARY KEY,
                identity_id TEXT NOT NULL,
                information TEXT NOT NULL,
                recorded_at TEXT NOT NULL
            )
            """
        )
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS visual_memory_relationships (
                first_memory_id TEXT NOT NULL,
                second_memory_id TEXT NOT NULL,
                relationship TEXT NOT NULL,
                PRIMARY KEY (first_memory_id, second_memory_id)
            )
            """
        )
        self.connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_visual_memories_identity
            ON visual_memories(identity_id, recorded_at)
            """
        )
        self.connection.commit()

        # Rehydrate Knowledge so existing recall/relationship APIs still work.
        self._last_memory_by_identity: dict[str, str] = {}
        self._memory_ids_by_identity: dict[str, list[str]] = {}
        self._restore()

    # Persistence hydration: rebuild the active Knowledge memory graph.
    def _restore(self):
        with self._lock:
            rows = self.connection.execute(
                """
                SELECT memory_id, identity_id, information
                FROM visual_memories ORDER BY recorded_at, rowid
                """
            ).fetchall()

            for memory_id, identity_id, encoded_information in rows:
                information = json.loads(encoded_information)
                self.knowledge.remember(memory_id, information)
                previous = self._last_memory_by_identity.get(identity_id)
                if previous is not None:
                    self.knowledge.relate_memories(
                        previous,
                        memory_id,
                        "same_face_identity_encounter",
                    )
                self._last_memory_by_identity[identity_id] = memory_id
                self._memory_ids_by_identity.setdefault(
                    identity_id, []
                ).append(memory_id)

            # Restore exact persisted links (including links spanning restarts).
            links = self.connection.execute(
                """
                SELECT first_memory_id, second_memory_id, relationship
                FROM visual_memory_relationships
                """
            ).fetchall()
            for first_id, second_id, relationship in links:
                if (
                    first_id in self.knowledge.memories
                    and second_id in self.knowledge.memories
                ):
                    self.knowledge.relate_memories(
                        first_id, second_id, relationship
                    )

    # Observation ingestion: persist first, then update the Knowledge view.
    def observe(self, observation) -> str:
        """Record one confirmed visual observation and link its encounters."""
        entity = observation.entity
        memory_id = str(uuid4())
        identity_id = entity.identity_id

        information = {
            "kind": "visual_observation",
            "timestamp": observation.timestamp,
            "source": observation.source,
            "change": observation.change,
            "entity": {
                "entity_type": entity.entity_type,
                "identity_id": identity_id,
                "person_number": getattr(entity, "person_number", None),
                "label": entity.label,
                "identity_status": getattr(
                    entity, "identity_status", "identified"
                ),
                "new_identity": bool(
                    getattr(entity, "new_identity", False)
                ),
                "similarity": float(entity.similarity),
                "bbox": list(entity.bbox),
                "detection_score": float(entity.detection_score),
            },
        }
        encoded_information = json.dumps(
            information, separators=(",", ":"), sort_keys=True
        )

        with self._lock:
            previous_memory_id = self._last_memory_by_identity.get(identity_id)

            # Commit durable record and relationship as one transaction.
            with self.connection:
                self.connection.execute(
                    """
                    INSERT INTO visual_memories
                        (memory_id, identity_id, information, recorded_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        memory_id,
                        identity_id,
                        encoded_information,
                        observation.timestamp,
                    ),
                )
                if previous_memory_id is not None:
                    self.connection.execute(
                        """
                        INSERT INTO visual_memory_relationships
                            (first_memory_id, second_memory_id, relationship)
                        VALUES (?, ?, ?)
                        """,
                        (
                            previous_memory_id,
                            memory_id,
                            "same_face_identity_encounter",
                        ),
                    )

            # Keep the in-memory Knowledge graph synchronized with SQLite.
            self.knowledge.remember(memory_id, information)
            if previous_memory_id is not None:
                self.knowledge.relate_memories(
                    previous_memory_id,
                    memory_id,
                    "same_face_identity_encounter",
                )
            self._last_memory_by_identity[identity_id] = memory_id
            self._memory_ids_by_identity.setdefault(
                identity_id, []
            ).append(memory_id)

        return memory_id

    # Retrieval: return persisted encounter IDs in chronological order.
    def encounters(self, identity_id: str) -> list[str]:
        """Return all stored observation memory IDs for one face identity."""
        with self._lock:
            return list(self._memory_ids_by_identity.get(identity_id, ()))

    # Lifecycle: close the database when Mind shuts down.
    def shutdown(self):
        with self._lock:
            self.connection.close()
