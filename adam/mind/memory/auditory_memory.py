"""Durable auditory episodes partitioned into daily, hourly-organized files.

AuditoryMemory stores completed speech experiences and restores them into the
shared Knowledge object. A transcript alone does not identify its speaker.
"""

# Persistence, serialization, synchronization, and daily database management.
import json
import sqlite3
from pathlib import Path
from threading import RLock
from uuid import uuid4

from adam.mind.knowledge.knowledge import Knowledge
from adam.mind.memory.daily_database import DailyDatabaseManager


class AuditoryMemory:
    """Persist speech experiences in one database per local calendar day."""

    def __init__(
        self,
        knowledge: Knowledge | None = None,
        database_path: str | Path = "~/.adam/memory/auditory",
        legacy_database_path: str | Path | None = None,
    ):
        # Shared cognitive store and independent auditory daily-file directory.
        self.knowledge = knowledge if knowledge is not None else Knowledge()
        self.database_path = Path(database_path).expanduser()
        self._lock = RLock()
        self._databases = DailyDatabaseManager(
            self.database_path, self._initialize_database
        )
        self._last_memory_by_source: dict[str, str] = {}
        self._memory_ids_by_source: dict[str, list[str]] = {}
        if legacy_database_path is not None:
            self._migrate_legacy_database(legacy_database_path)
        self._restore()

    # Schema: store each speech event's local hour and durable source-sequence link.
    @staticmethod
    def _initialize_database(connection):
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS auditory_memories (
                memory_id TEXT PRIMARY KEY,
                source TEXT NOT NULL,
                information TEXT NOT NULL,
                recorded_at TEXT NOT NULL,
                hour INTEGER NOT NULL CHECK (hour BETWEEN 0 AND 23)
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS auditory_memory_relationships (
                first_memory_id TEXT NOT NULL,
                second_memory_id TEXT NOT NULL,
                relationship TEXT NOT NULL,
                PRIMARY KEY (first_memory_id, second_memory_id)
            )
            """
        )
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_auditory_memories_source
            ON auditory_memories(source, recorded_at)
            """
        )
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_auditory_memories_hour
            ON auditory_memories(hour, recorded_at)
            """
        )

    # Legacy migration: copy old speech records and leave the source database intact.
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
            if "auditory_memories" not in tables:
                return
            rows = source.execute(
                """
                SELECT memory_id, source, information, recorded_at
                FROM auditory_memories ORDER BY recorded_at, rowid
                """
            ).fetchall()
            recorded_at_by_id = {}
            for memory_id, audio_source, information, recorded_at in rows:
                connection, hour = self._databases.for_timestamp(recorded_at)
                with connection:
                    connection.execute(
                        """
                        INSERT OR IGNORE INTO auditory_memories
                            (memory_id, source, information, recorded_at, hour)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (memory_id, audio_source, information, recorded_at, hour),
                    )
                recorded_at_by_id[memory_id] = recorded_at
            if "auditory_memory_relationships" in tables:
                links = source.execute(
                    """
                    SELECT first_memory_id, second_memory_id, relationship
                    FROM auditory_memory_relationships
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
                            INSERT OR IGNORE INTO auditory_memory_relationships
                                (first_memory_id, second_memory_id, relationship)
                            VALUES (?, ?, ?)
                            """,
                            (first_id, second_id, relationship),
                        )
        finally:
            source.close()

    # Restoration: rebuild speech memories and source chronology across daily files.
    def _restore(self):
        with self._lock:
            rows, links = [], []
            for path, connection in self._databases.existing():
                rows.extend(
                    (recorded_at, path.name, rowid, memory_id, audio_source, info)
                    for rowid, memory_id, audio_source, info, recorded_at
                    in connection.execute(
                        """
                        SELECT rowid, memory_id, source, information, recorded_at
                        FROM auditory_memories
                        """
                    ).fetchall()
                )
                links.extend(connection.execute(
                    """
                    SELECT first_memory_id, second_memory_id, relationship
                    FROM auditory_memory_relationships
                    """
                ).fetchall())
            for _, _, _, memory_id, audio_source, encoded_information in sorted(rows):
                information = json.loads(encoded_information)
                self.knowledge.remember(memory_id, information)
                previous = self._last_memory_by_source.get(audio_source)
                if previous is not None:
                    self.knowledge.relate_memories(
                        previous, memory_id, "same_audio_source_sequence"
                    )
                self._last_memory_by_source[audio_source] = memory_id
                self._memory_ids_by_source.setdefault(audio_source, []).append(memory_id)
            # Restore exact persisted links, including links crossing midnight.
            for first_id, second_id, relationship in links:
                if first_id in self.knowledge.memories and second_id in self.knowledge.memories:
                    self.knowledge.relate_memories(first_id, second_id, relationship)

    # Observation ingestion: save completed speech before updating Knowledge.
    def observe(self, observation) -> str:
        """Persist one completed speech observation and link its source sequence."""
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
        connection, hour = self._databases.for_timestamp(observation.timestamp)
        with self._lock:
            previous_memory_id = self._last_memory_by_source.get(observation.source)
            with connection:
                connection.execute(
                    """
                    INSERT INTO auditory_memories
                        (memory_id, source, information, recorded_at, hour)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (memory_id, observation.source, encoded_information,
                     observation.timestamp, hour),
                )
                if previous_memory_id is not None:
                    connection.execute(
                        """
                        INSERT INTO auditory_memory_relationships
                            (first_memory_id, second_memory_id, relationship)
                        VALUES (?, ?, ?)
                        """,
                        (previous_memory_id, memory_id, "same_audio_source_sequence"),
                    )
            self.knowledge.remember(memory_id, information)
            if previous_memory_id is not None:
                self.knowledge.relate_memories(
                    previous_memory_id, memory_id, "same_audio_source_sequence"
                )
            self._last_memory_by_source[observation.source] = memory_id
            self._memory_ids_by_source.setdefault(observation.source, []).append(memory_id)
        return memory_id

    # Retrieval: list saved speech memory IDs captured from one audio source.
    def observations(self, source: str) -> list[str]:
        with self._lock:
            return list(self._memory_ids_by_source.get(source, ()))

    # Lifecycle: close all daily database connections safely.
    def shutdown(self):
        with self._lock:
            self._databases.close()
