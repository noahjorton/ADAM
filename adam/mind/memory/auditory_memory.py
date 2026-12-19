"""Durable auditory memory with distinct transcript and audio-recording sections.

Each local day has one SQLite database per auditory stream. Raw WAV files are
stored separately under the same day/hour organization.
"""

# Persistence, migration, serialization, and daily database management.
import json
import sqlite3
from pathlib import Path
from threading import RLock
from uuid import uuid4

from adam.mind.knowledge.knowledge import Knowledge
from adam.mind.memory.daily_database import DailyDatabaseManager


# Auditory memory: transcripts and original audio recordings remain distinct.
class AuditoryMemory:
    """Persist interpreted speech and recorded sound as separate memory types."""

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
        self._last_transcript_by_source: dict[str, str] = {}
        self._transcript_ids_by_source: dict[str, list[str]] = {}
        self._clip_ids_by_source: dict[str, list[str]] = {}
        if legacy_database_path is not None:
            self._migrate_legacy_database(legacy_database_path)
        self._restore()

    # Schema: transcripts, original audio clip metadata, and transcript chronology.
    @staticmethod
    def _initialize_database(connection):
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS transcripts (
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
            CREATE TABLE IF NOT EXISTS transcript_relationships (
                first_memory_id TEXT NOT NULL,
                second_memory_id TEXT NOT NULL,
                relationship TEXT NOT NULL,
                PRIMARY KEY (first_memory_id, second_memory_id)
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS audio_clips (
                clip_id TEXT PRIMARY KEY,
                source TEXT NOT NULL,
                file_path TEXT NOT NULL,
                recorded_at TEXT NOT NULL,
                duration REAL NOT NULL,
                sample_rate INTEGER NOT NULL,
                channels INTEGER NOT NULL,
                hour INTEGER NOT NULL CHECK (hour BETWEEN 0 AND 23)
            )
            """
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_transcripts_source "
            "ON transcripts(source, recorded_at)"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_transcripts_hour "
            "ON transcripts(hour, recorded_at)"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_audio_clips_source "
            "ON audio_clips(source, recorded_at)"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_audio_clips_hour "
            "ON audio_clips(hour, recorded_at)"
        )

        # In-place migration: preserve transcript rows from earlier daily databases.
        tables = {
            row[0] for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        if "auditory_memories" in tables:
            connection.execute(
                """
                INSERT OR IGNORE INTO transcripts
                    (memory_id, source, information, recorded_at, hour)
                SELECT memory_id, source, information, recorded_at, hour
                FROM auditory_memories
                """
            )
        if "auditory_memory_relationships" in tables:
            connection.execute(
                """
                INSERT OR IGNORE INTO transcript_relationships
                    (first_memory_id, second_memory_id, relationship)
                SELECT first_memory_id, second_memory_id, relationship
                FROM auditory_memory_relationships
                """
            )

    # Legacy migration: copy the former single-file transcript store without deletion.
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
            old_table = (
                "auditory_memories" if "auditory_memories" in tables
                else "transcripts" if "transcripts" in tables
                else None
            )
            if old_table is None:
                return
            rows = source.execute(
                f"SELECT memory_id, source, information, recorded_at "
                f"FROM {old_table} ORDER BY recorded_at, rowid"
            ).fetchall()
            recorded_at_by_id = {}
            for memory_id, audio_source, information, recorded_at in rows:
                connection, hour = self._databases.for_timestamp(recorded_at)
                with connection:
                    connection.execute(
                        """
                        INSERT OR IGNORE INTO transcripts
                            (memory_id, source, information, recorded_at, hour)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (memory_id, audio_source, information, recorded_at, hour),
                    )
                recorded_at_by_id[memory_id] = recorded_at

            old_links = (
                "auditory_memory_relationships"
                if "auditory_memory_relationships" in tables
                else "transcript_relationships"
                if "transcript_relationships" in tables
                else None
            )
            if old_links:
                links = source.execute(
                    f"SELECT first_memory_id, second_memory_id, relationship "
                    f"FROM {old_links}"
                ).fetchall()
                for first_id, second_id, relationship in links:
                    recorded_at = recorded_at_by_id.get(second_id)
                    if recorded_at is None:
                        continue
                    connection, _ = self._databases.for_timestamp(recorded_at)
                    with connection:
                        connection.execute(
                            """
                            INSERT OR IGNORE INTO transcript_relationships
                                (first_memory_id, second_memory_id, relationship)
                            VALUES (?, ?, ?)
                            """,
                            (first_id, second_id, relationship),
                        )
        finally:
            source.close()

    # Restoration: rebuild both memory types and transcript sequence links.
    def _restore(self):
        with self._lock:
            transcripts, clips, links = [], [], []
            for path, connection in self._databases.existing():
                transcripts.extend(
                    (recorded_at, path.name, rowid, memory_id, audio_source, info)
                    for rowid, memory_id, audio_source, info, recorded_at
                    in connection.execute(
                        """
                        SELECT rowid, memory_id, source, information, recorded_at
                        FROM transcripts
                        """
                    ).fetchall()
                )
                clips.extend(connection.execute(
                    """
                    SELECT clip_id, source, file_path, recorded_at,
                           duration, sample_rate, channels
                    FROM audio_clips
                    """
                ).fetchall())
                links.extend(connection.execute(
                    """
                    SELECT first_memory_id, second_memory_id, relationship
                    FROM transcript_relationships
                    """
                ).fetchall())

            for _, _, _, memory_id, audio_source, encoded in sorted(transcripts):
                information = json.loads(encoded)
                self.knowledge.remember(memory_id, information)
                previous = self._last_transcript_by_source.get(audio_source)
                if previous is not None:
                    self.knowledge.relate_memories(
                        previous, memory_id, "same_audio_source_sequence"
                    )
                self._last_transcript_by_source[audio_source] = memory_id
                self._transcript_ids_by_source.setdefault(audio_source, []).append(memory_id)

            for clip_id, audio_source, file_path, recorded_at, duration, rate, channels in clips:
                information = {
                    "kind": "audio_clip",
                    "timestamp": recorded_at,
                    "source": audio_source,
                    "file_path": file_path,
                    "duration": duration,
                    "sample_rate": rate,
                    "channels": channels,
                }
                self.knowledge.remember(clip_id, information)
                self._clip_ids_by_source.setdefault(audio_source, []).append(clip_id)

            # Restore exact persisted links, including links crossing midnight.
            for first_id, second_id, relationship in links:
                if first_id in self.knowledge.memories and second_id in self.knowledge.memories:
                    self.knowledge.relate_memories(first_id, second_id, relationship)

    # Transcript ingestion: persist recognized words independently of audio files.
    def observe(self, observation) -> str:
        """Persist one completed transcript and link it to the source chronology."""
        memory_id = str(uuid4())
        information = {
            "kind": "transcript",
            "timestamp": observation.timestamp,
            "source": observation.source,
            "text": observation.text,
            "line_id": observation.line_id,
            "start_time": float(observation.start_time),
            "duration": float(observation.duration),
            "complete": bool(observation.complete),
        }
        encoded = json.dumps(information, separators=(",", ":"), sort_keys=True)
        connection, hour = self._databases.for_timestamp(observation.timestamp)
        with self._lock:
            previous = self._last_transcript_by_source.get(observation.source)
            with connection:
                connection.execute(
                    """
                    INSERT INTO transcripts
                        (memory_id, source, information, recorded_at, hour)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (memory_id, observation.source, encoded, observation.timestamp, hour),
                )
                if previous is not None:
                    connection.execute(
                        """
                        INSERT INTO transcript_relationships
                            (first_memory_id, second_memory_id, relationship)
                        VALUES (?, ?, ?)
                        """,
                        (previous, memory_id, "same_audio_source_sequence"),
                    )
            self.knowledge.remember(memory_id, information)
            if previous is not None:
                self.knowledge.relate_memories(
                    previous, memory_id, "same_audio_source_sequence"
                )
            self._last_transcript_by_source[observation.source] = memory_id
            self._transcript_ids_by_source.setdefault(observation.source, []).append(memory_id)
        return memory_id

    # Audio ingestion: persist the WAV file's location and recording properties.
    def observe_audio_clip(self, clip) -> str:
        """Persist metadata for one already-written original audio clip."""
        clip_id = str(uuid4())
        connection, hour = self._databases.for_timestamp(clip.timestamp)
        information = {
            "kind": "audio_clip",
            "timestamp": clip.timestamp,
            "source": clip.source,
            "file_path": str(clip.file_path),
            "duration": float(clip.duration),
            "sample_rate": int(clip.sample_rate),
            "channels": int(clip.channels),
        }
        with self._lock, connection:
            connection.execute(
                """
                INSERT INTO audio_clips
                    (clip_id, source, file_path, recorded_at, duration,
                     sample_rate, channels, hour)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    clip_id, clip.source, str(clip.file_path), clip.timestamp,
                    float(clip.duration), int(clip.sample_rate), int(clip.channels), hour,
                ),
            )
            self.knowledge.remember(clip_id, information)
            self._clip_ids_by_source.setdefault(clip.source, []).append(clip_id)
        return clip_id

    # Retrieval: expose transcript and recording indexes independently.
    def transcripts(self, source: str) -> list[str]:
        with self._lock:
            return list(self._transcript_ids_by_source.get(source, ()))

    def audio_clips(self, source: str) -> list[str]:
        with self._lock:
            return list(self._clip_ids_by_source.get(source, ()))

    # Compatibility: existing callers asking for observations receive transcript IDs.
    def observations(self, source: str) -> list[str]:
        return self.transcripts(source)

    # Lifecycle: close all daily database connections safely.
    def shutdown(self):
        with self._lock:
            self._databases.close()
