"""Privileged teaching sessions, separate from ADAM's ordinary learning.

Learning Mode does not create perceptions or invent associations. It provides
an authenticated session in which a learning mechanism can submit experiences
for review, and records whether each proposed lesson was accepted or rejected.
"""

import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from uuid import uuid4


_PIN_PATTERN = re.compile(r"^[0-9]{12}$")
_PBKDF2_ITERATIONS = 310_000


class LearningMode:
    """Manage privileged teaching sessions and their reviewed lessons."""

    def __init__(
        self,
        knowledge=None,
        database_path: str | Path = "memory/learning/learning.sqlite3",
        owner_authenticator=None,
    ):
        self.knowledge = knowledge
        self.database_path = Path(database_path).expanduser()
        self.owner_authenticator = owner_authenticator
        self._lock = RLock()
        self._session = None
        self.database_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._connection = sqlite3.connect(
            self.database_path, check_same_thread=False
        )
        try:
            os.chmod(self.database_path, 0o600)
        except OSError:
            pass
        self._initialize_database()
        self._restore_confirmed_lessons()

    # Durable records: PIN verifier, proposed lessons, and review outcomes.
    def _initialize_database(self):
        with self._connection:
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS access_control (
                    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                    salt BLOB NOT NULL,
                    pin_hash BLOB NOT NULL,
                    iterations INTEGER NOT NULL
                )
                """
            )
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS lessons (
                    lesson_id TEXT PRIMARY KEY,
                    experience TEXT NOT NULL,
                    provenance TEXT NOT NULL,
                    status TEXT NOT NULL
                        CHECK (status IN ('pending', 'confirmed', 'rejected')),
                    authorization_method TEXT NOT NULL
                        CHECK (authorization_method IN ('pin', 'owner')),
                    session_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    reviewed_at TEXT
                )
                """
            )
            self._connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_learning_lessons_status
                ON lessons(status, created_at)
                """
            )

    @staticmethod
    def _validate_pin(pin):
        if not isinstance(pin, str) or not _PIN_PATTERN.fullmatch(pin):
            raise ValueError("The Learning Mode PIN must contain exactly 12 digits.")

    @staticmethod
    def _derive_pin_hash(pin, salt, iterations):
        return hashlib.pbkdf2_hmac(
            "sha256", pin.encode("ascii"), salt, iterations
        )

    # PIN setup: store only a salted, deliberately expensive verifier.
    def configure_pin(self, pin, current_pin=None):
        self._validate_pin(pin)
        with self._lock:
            existing = self._connection.execute(
                "SELECT salt, pin_hash, iterations FROM access_control "
                "WHERE singleton = 1"
            ).fetchone()
            if existing is not None:
                if current_pin is None:
                    raise PermissionError(
                        "Changing the Learning Mode PIN requires the current PIN."
                    )
                self._validate_pin(current_pin)
                salt, stored_hash, iterations = existing
                candidate = self._derive_pin_hash(
                    current_pin, salt, iterations
                )
                if not hmac.compare_digest(candidate, stored_hash):
                    raise PermissionError("The current PIN is incorrect.")

            salt = secrets.token_bytes(32)
            pin_hash = self._derive_pin_hash(
                pin, salt, _PBKDF2_ITERATIONS
            )
            with self._connection:
                self._connection.execute(
                    """
                    INSERT INTO access_control
                        (singleton, salt, pin_hash, iterations)
                    VALUES (1, ?, ?, ?)
                    ON CONFLICT(singleton) DO UPDATE SET
                        salt = excluded.salt,
                        pin_hash = excluded.pin_hash,
                        iterations = excluded.iterations
                    """,
                    (salt, pin_hash, _PBKDF2_ITERATIONS),
                )

    def _verify_pin(self, pin):
        self._validate_pin(pin)
        row = self._connection.execute(
            "SELECT salt, pin_hash, iterations FROM access_control "
            "WHERE singleton = 1"
        ).fetchone()
        if row is None:
            raise PermissionError("Learning Mode PIN has not been configured.")
        salt, stored_hash, iterations = row
        candidate = self._derive_pin_hash(pin, salt, iterations)
        if not hmac.compare_digest(candidate, stored_hash):
            raise PermissionError("The Learning Mode PIN is incorrect.")

    # Activation: only a valid PIN or a trusted owner-authentication provider.
    def activate(self, pin):
        with self._lock:
            if self.active:
                return self._session["session_id"]
            self._verify_pin(pin)
            return self._begin_session("pin")

    def activate_as_owner(self):
        with self._lock:
            if self.active:
                return self._session["session_id"]
            if self.owner_authenticator is None:
                raise PermissionError(
                    "Owner authentication is not connected to Learning Mode."
                )
            if not self.owner_authenticator():
                raise PermissionError("Owner authentication failed.")
            return self._begin_session("owner")

    def _begin_session(self, method):
        self._session = {
            "session_id": str(uuid4()),
            "authorization_method": method,
            "activated_at": datetime.now(timezone.utc).isoformat(),
        }
        return self._session["session_id"]

    @property
    def active(self):
        with self._lock:
            return self._session is not None

    @property
    def session(self):
        with self._lock:
            return dict(self._session) if self._session is not None else None

    # Deactivation ends privileged teaching but leaves all lesson records intact.
    def deactivate(self):
        with self._lock:
            was_active = self._session is not None
            self._session = None
            return was_active

    # Submission: preserve the experience and its origin without assuming truth.
    def propose(self, experience, provenance=None):
        with self._lock:
            if self._session is None:
                raise PermissionError("Learning Mode is not active.")
            if not isinstance(experience, dict):
                raise TypeError("A learning experience must be a structured mapping.")

            try:
                encoded_experience = json.dumps(
                    experience, separators=(",", ":"), sort_keys=True
                )
                encoded_provenance = json.dumps(
                    provenance or {}, separators=(",", ":"), sort_keys=True
                )
            except (TypeError, ValueError) as error:
                raise ValueError(
                    "Learning experiences and provenance must be serializable."
                ) from error

            lesson_id = str(uuid4())
            created_at = datetime.now(timezone.utc).isoformat()
            with self._connection:
                self._connection.execute(
                    """
                    INSERT INTO lessons (
                        lesson_id, experience, provenance, status,
                        authorization_method, session_id, created_at
                    ) VALUES (?, ?, ?, 'pending', ?, ?, ?)
                    """,
                    (
                        lesson_id,
                        encoded_experience,
                        encoded_provenance,
                        self._session["authorization_method"],
                        self._session["session_id"],
                        created_at,
                    ),
                )
            return lesson_id

    # Review: confirmation enters Knowledge; rejection remains recorded only here.
    def confirm(self, lesson_id):
        with self._lock:
            self._require_active_session()
            row = self._get_lesson_row(lesson_id)
            if row is None:
                raise KeyError(f"Unknown learning lesson: {lesson_id}")
            if row[3] != "pending":
                raise ValueError(f"Lesson is already {row[3]}.")

            reviewed_at = datetime.now(timezone.utc).isoformat()
            with self._connection:
                self._connection.execute(
                    """
                    UPDATE lessons SET status = 'confirmed', reviewed_at = ?
                    WHERE lesson_id = ? AND status = 'pending'
                    """,
                    (reviewed_at, lesson_id),
                )

            if self.knowledge is not None:
                self.knowledge.remember(
                    self._memory_id(lesson_id),
                    {
                        "kind": "confirmed_teaching",
                        "experience": json.loads(row[1]),
                        "provenance": json.loads(row[2]),
                        "acquisition": "learning_mode",
                        "authorization_method": row[4],
                        "lesson_id": lesson_id,
                        "created_at": row[5],
                        "confirmed_at": reviewed_at,
                    },
                )
            return self.lesson(lesson_id)

    def reject(self, lesson_id):
        with self._lock:
            self._require_active_session()
            row = self._get_lesson_row(lesson_id)
            if row is None:
                raise KeyError(f"Unknown learning lesson: {lesson_id}")
            if row[3] != "pending":
                raise ValueError(f"Lesson is already {row[3]}.")

            reviewed_at = datetime.now(timezone.utc).isoformat()
            with self._connection:
                self._connection.execute(
                    """
                    UPDATE lessons SET status = 'rejected', reviewed_at = ?
                    WHERE lesson_id = ? AND status = 'pending'
                    """,
                    (reviewed_at, lesson_id),
                )
            return self.lesson(lesson_id)

    def _require_active_session(self):
        if self._session is None:
            raise PermissionError("Learning Mode is not active.")

    def _get_lesson_row(self, lesson_id):
        return self._connection.execute(
            """
            SELECT lesson_id, experience, provenance, status,
                   authorization_method, created_at, reviewed_at, session_id
            FROM lessons WHERE lesson_id = ?
            """,
            (lesson_id,),
        ).fetchone()

    @staticmethod
    def _memory_id(lesson_id):
        return f"learning:{lesson_id}"

    def lesson(self, lesson_id):
        with self._lock:
            row = self._get_lesson_row(lesson_id)
            if row is None:
                return None
            return {
                "lesson_id": row[0],
                "experience": json.loads(row[1]),
                "provenance": json.loads(row[2]),
                "status": row[3],
                "authorization_method": row[4],
                "created_at": row[5],
                "reviewed_at": row[6],
                "session_id": row[7],
            }

    def lessons(self, status=None):
        with self._lock:
            if status is not None and status not in {
                "pending", "confirmed", "rejected"
            }:
                raise ValueError("Unknown lesson status.")
            if status is None:
                rows = self._connection.execute(
                    "SELECT lesson_id FROM lessons ORDER BY created_at"
                ).fetchall()
            else:
                rows = self._connection.execute(
                    "SELECT lesson_id FROM lessons WHERE status = ? "
                    "ORDER BY created_at",
                    (status,),
                ).fetchall()
            return [self.lesson(row[0]) for row in rows]

    # Restoration: confirmed teaching survives restart as Knowledge memories.
    def _restore_confirmed_lessons(self):
        if self.knowledge is None:
            return
        rows = self._connection.execute(
            """
            SELECT lesson_id, experience, provenance, authorization_method,
                   created_at, reviewed_at
            FROM lessons WHERE status = 'confirmed'
            ORDER BY created_at
            """
        ).fetchall()
        for lesson_id, experience, provenance, method, created_at, reviewed_at in rows:
            self.knowledge.remember(
                self._memory_id(lesson_id),
                {
                    "kind": "confirmed_teaching",
                    "experience": json.loads(experience),
                    "provenance": json.loads(provenance),
                    "acquisition": "learning_mode",
                    "authorization_method": method,
                    "lesson_id": lesson_id,
                    "created_at": created_at,
                    "confirmed_at": reviewed_at,
                },
            )

    def shutdown(self):
        with self._lock:
            self._session = None
            self._connection.close()
