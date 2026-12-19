"""Durable visual episodes partitioned into daily, hourly-organized files.

VisualMemory persists Eyes observations and their relationships, then restores
them into the shared Knowledge object. It does not infer real-world identity.
"""

# Persistence, serialization, synchronization, and date-partitioned storage.
import json
import sqlite3
from pathlib import Path
from threading import RLock
from uuid import uuid4

from adam.mind.knowledge.knowledge import Knowledge
from adam.mind.memory.daily_database import DailyDatabaseManager


class VisualMemory:
    """Persist visual encounters in one database per local calendar day."""

    def __init__(
        self,
        knowledge: Knowledge | None = None,
        database_path: str | Path = "~/.adam/memory/visual",
        legacy_database_path: str | Path | None = None,
    ):
        # Shared cognitive store and independent visual daily-file directory.
        self.knowledge = knowledge if knowledge is not None else Knowledge()
        self.database_path = Path(database_path).expanduser()
        self._lock = RLock()
        self._databases = DailyDatabaseManager(
            self.database_path, self._initialize_database
        )
        self._last_memory_by_identity: dict[str, str] = {}
        self._memory_ids_by_identity: dict[str, list[str]] = {}
        if legacy_database_path is not None:
            self._migrate_legacy_database(legacy_database_path)
        self._restore()

    # Schema: each observation stores its local hour; links can cross daily files.
    @staticmethod
    def _initialize_database(connection):
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS visual_memories (
                memory_id TEXT PRIMARY KEY,
                identity_id TEXT NOT NULL,
                information TEXT NOT NULL,
                recorded_at TEXT NOT NULL,
                hour INTEGER NOT NULL CHECK (hour BETWEEN 0 AND 23)
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS visual_memory_relationships (
                first_memory_id TEXT NOT NULL,
                second_memory_id TEXT NOT NULL,
                relationship TEXT NOT NULL,
                PRIMARY KEY (first_memory_id, second_memory_id)
            )
            """
        )
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_visual_memories_identity
            ON visual_memories(identity_id, recorded_at)
            """
        )
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_visual_memories_hour
            ON visual_memories(hour, recorded_at)
            """
        )

    # Legacy migration: copy old records and links without deleting the originals.
    def _migrate_legacy_database(self, legacy_database_path):
        legacy_path = Path(legacy_database_path).expanduser()
        if not legacy_path.is_file():
            return
        source = sqlite3.connect(legacy_path)
        try:
            tables = {
                row[0] for row in source.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
            if "visual_memories" not in tables:
                return
            rows = source.execute(
                """
                SELECT memory_id, identity_id, information, recorded_at
                FROM visual_memories ORDER BY recorded_at, rowid
                """
            ).fetchall()
            recorded_at_by_id = {}
            for memory_id, identity_id, information, recorded_at in rows:
                connection, hour = self._databases.for_timestamp(recorded_at)
                with connection:
                    connection.execute(
                        """
                        INSERT OR IGNORE INTO visual_memories
                            (memory_id, identity_id, information, recorded_at, hour)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (memory_id, identity_id, information, recorded_at, hour),
                    )
                recorded_at_by_id[memory_id] = recorded_at
            if "visual_memory_relationships" in tables:
                links = source.execute(
                    """
                    SELECT first_memory_id, second_memory_id, relationship
                    FROM visual_memory_relationships
                    """
                ).fetchall()
                for first_id, second_id, relationship in links:
                    recorded_at = recorded_at_by_id.get(second_id)
                    if recorded_at is None:
                        continue
                    connection, _ = self._databases.for_timestamp(recorded_at)
                    with connection:
                        connection.execute(
                            """
                            INSERT OR IGNORE INTO visual_memory_relationships
                                (first_memory_id, second_memory_id, relationship)
                            VALUES (?, ?, ?)
                            """,
                            (first_id, second_id, relationship),
                        )
        finally:
            source.close()

    # Restoration: rebuild chronological memories and links across all daily files.
    def _restore(self):
        with self._lock:
            rows, links = [], []
            for path, connection in self._databases.existing():
                rows.extend(
                    (recorded_at, path.name, rowid, memory_id, identity_id, info)
                    for rowid, memory_id, identity_id, info, recorded_at
                    in connection.execute(
                        """
                        SELECT rowid, memory_id, identity_id, information, recorded_at
                        FROM visual_memories
                        """
                    ).fetchall()
                )
                links.extend(connection.execute(
                    """
                    SELECT first_memory_id, second_memory_id, relationship
                    FROM visual_memory_relationships
                    """
                ).fetchall())
            for _, _, _, memory_id, identity_id, encoded_information in sorted(rows):
                information = json.loads(encoded_information)
                self.knowledge.remember(memory_id, information)
                previous = self._last_memory_by_identity.get(identity_id)
                if previous is not None:
                    self.knowledge.relate_memories(
                        previous, memory_id, "same_face_identity_encounter"
                    )
                self._last_memory_by_identity[identity_id] = memory_id
                self._memory_ids_by_identity.setdefault(identity_id, []).append(memory_id)
            # Restore persisted links, including relationships crossing midnight.
            for first_id, second_id, relationship in links:
                if first_id in self.knowledge.memories and second_id in self.knowledge.memories:
                    self.knowledge.relate_memories(first_id, second_id, relationship)

    # Observation ingestion: commit the event before updating the Knowledge view.
    def observe(self, observation) -> str:
        """Persist one confirmed visual observation and link its encounters."""
        entity = observation.entity
        memory_id = str(uuid4())
        information = {
            "kind": "visual_observation",
            "timestamp": observation.timestamp,
            "source": observation.source,
            "change": observation.change,
            "entity": {
                "entity_type": entity.entity_type,
                "identity_id": entity.identity_id,
                "person_number": getattr(entity, "person_number", None),
                "label": entity.label,
                "identity_status": getattr(entity, "identity_status", "identified"),
                "new_identity": bool(getattr(entity, "new_identity", False)),
                "similarity": float(entity.similarity),
                "bbox": list(entity.bbox),
                "detection_score": float(entity.detection_score),
            },
        }
        encoded_information = json.dumps(
            information, separators=(",", ":"), sort_keys=True
        )
        connection, hour = self._databases.for_timestamp(observation.timestamp)
        with self._lock:
            previous_memory_id = self._last_memory_by_identity.get(entity.identity_id)
            with connection:
                connection.execute(
                    """
                    INSERT INTO visual_memories
                        (memory_id, identity_id, information, recorded_at, hour)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (memory_id, entity.identity_id, encoded_information,
                     observation.timestamp, hour),
                )
                if previous_memory_id is not None:
                    connection.execute(
                        """
                        INSERT INTO visual_memory_relationships
                            (first_memory_id, second_memory_id, relationship)
                        VALUES (?, ?, ?)
                        """,
                        (previous_memory_id, memory_id, "same_face_identity_encounter"),
                    )
            self.knowledge.remember(memory_id, information)
            if previous_memory_id is not None:
                self.knowledge.relate_memories(
                    previous_memory_id, memory_id, "same_face_identity_encounter"
                )
            self._last_memory_by_identity[entity.identity_id] = memory_id
            self._memory_ids_by_identity.setdefault(entity.identity_id, []).append(memory_id)
        return memory_id

    # Retrieval: return all encounters for one persistent face identity.
    def encounters(self, identity_id: str) -> list[str]:
        with self._lock:
            return list(self._memory_ids_by_identity.get(identity_id, ()))

    # Lifecycle: close all daily database connections safely.
    def shutdown(self):
        with self._lock:
            self._databases.close()
