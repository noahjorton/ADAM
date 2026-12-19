"""Shared SQLite connection management for day-partitioned memory streams."""

# Local date/hour calculation and SQLite lifecycle utilities.
import sqlite3
from datetime import datetime
from pathlib import Path
from threading import RLock


class DailyDatabaseManager:
    """Open one SQLite database per local calendar day."""

    def __init__(self, directory: str | Path, initialize_database):
        # Each sensory stream supplies its own table/schema initializer.
        self.directory = Path(directory).expanduser()
        self.directory.mkdir(parents=True, exist_ok=True)
        self._initialize_database = initialize_database
        self._connections: dict[str, sqlite3.Connection] = {}
        self._lock = RLock()

    # Timestamp partitioning: use the host's local timezone for day and hour.
    @staticmethod
    def local_datetime(timestamp: str) -> datetime:
        return datetime.fromisoformat(timestamp).astimezone()

    # Database selection: one file per local date, with the hour stored per row.
    def for_timestamp(self, timestamp: str):
        local_time = self.local_datetime(timestamp)
        day = local_time.date().isoformat()
        connection = self._open(self.directory / f"{day}.sqlite3")
        return connection, local_time.hour

    # Database opening: initialize schema once and reuse the connection.
    def _open(self, path: Path) -> sqlite3.Connection:
        key = path.stem
        with self._lock:
            if key not in self._connections:
                connection = sqlite3.connect(path, check_same_thread=False)
                self._initialize_database(connection)
                connection.commit()
                self._connections[key] = connection
            return self._connections[key]

    # Restoration: open all existing daily files in chronological filename order.
    def existing(self):
        with self._lock:
            return [
                (path, self._open(path))
                for path in sorted(self.directory.glob("????-??-??.sqlite3"))
            ]

    # Legacy migration: select a target daily file for a known local date.
    def for_day(self, day: str):
        datetime.strptime(day, "%Y-%m-%d")
        return self._open(self.directory / f"{day}.sqlite3")

    # Shutdown: close every daily connection owned by this sensory memory.
    def close(self):
        with self._lock:
            for connection in self._connections.values():
                connection.close()
            self._connections.clear()
