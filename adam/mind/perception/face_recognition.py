"""Persistent facial recognition using local face embeddings.

Source face images are not retained. When enabled, unmatched sufficiently
clear faces receive anonymous persistent identities. A label is not proof of
a real-world identity. Buffalo_L pretrained weights have separate licensing
terms; review them before commercial use.
"""
from dataclasses import dataclass
from pathlib import Path
import sqlite3
from datetime import datetime, timezone
from uuid import uuid4
from threading import RLock

import numpy as np


# Recognition result: a similarity match is not a verified identity claim.
@dataclass(frozen=True)
class FaceMatch:
    identity_id: str | None
    name: str | None
    similarity: float
    bbox: tuple[int, int, int, int]
    detection_score: float
    identity_status: str = "identified"
    new_identity: bool = False

    @property
    def recognized(self) -> bool:
        return self.identity_id is not None


# Model adapter: InsightFace embeddings plus local SQLite identity templates.
class FaceRecognizer:
    """Detect faces, optionally enroll unknown faces, and recognize encounters."""

    def __init__(
        self,
        database_path: str | Path = "~/.adam/faces.sqlite3",
        threshold: float = 0.45,
        min_detection_score: float = 0.60,
        app=None,
        model_root: str | Path = "~/.insightface",
        model_name: str = "buffalo_l",
        auto_enroll_unknown: bool = False,
    ):
        # Configuration validation and local-only model provisioning.
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        if not 0.0 <= min_detection_score <= 1.0:
            raise ValueError("min_detection_score must be between 0 and 1")

        self.threshold = threshold
        self.min_detection_score = min_detection_score
        self.auto_enroll_unknown = auto_enroll_unknown

        if app is None:
            model_root = Path(model_root).expanduser()
            model_dir = model_root / "models" / model_name
            if not model_dir.is_dir() or not any(model_dir.glob("*.onnx")):
                raise FileNotFoundError(
                    f"Local InsightFace model pack not found at {model_dir}. "
                    "Provision the model pack before starting ADAM."
                )

            from insightface.app import FaceAnalysis

            app = FaceAnalysis(
                name=model_name,
                root=str(model_root),
                providers=["CPUExecutionProvider"],
            )
            app.prepare(ctx_id=-1, det_size=(640, 640))

        self.app = app
        # The recognizer is created by the runtime thread and used by Eyes' worker.
        self._lock = RLock()
        self.database_path = Path(database_path).expanduser()
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.database_path, check_same_thread=False)
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS identities (
                identity_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                embedding BLOB NOT NULL,
                created_at TEXT NOT NULL,
                last_seen_at TEXT,
                identity_status TEXT NOT NULL DEFAULT 'identified'
            )
            """
        )
        columns = {
            row[1]
            for row in self.connection.execute(
                "PRAGMA table_info(identities)"
            ).fetchall()
        }
        if "identity_status" not in columns:
            self.connection.execute(
                "ALTER TABLE identities ADD COLUMN "
                "identity_status TEXT NOT NULL DEFAULT 'identified'"
            )
        self.connection.commit()

    # Embedding preparation: normalize vectors for cosine similarity.
    @staticmethod
    def _embedding(face) -> np.ndarray:
        embedding = np.asarray(
            face.normed_embedding, dtype=np.float32
        ).reshape(-1)
        norm = np.linalg.norm(embedding)
        if norm == 0:
            raise ValueError("Face model returned an empty embedding")
        return embedding / norm

    # Database access: all SQLite operations share one re-entrant lock.
    def _stored_identities(self):
        with self._lock:
            return self._load_stored_identities()

    def _load_stored_identities(self):
        rows = self.connection.execute(
            "SELECT identity_id, name, embedding, identity_status "
            "FROM identities"
        ).fetchall()
        return [
            (
                identity_id,
                name,
                np.frombuffer(blob, dtype=np.float32),
                status,
            )
            for identity_id, name, blob, status in rows
        ]

    def _store_identity(self, embedding, name, status):
        with self._lock:
            return self._insert_identity(embedding, name, status)

    def _insert_identity(self, embedding, name, status):
        identity_id = str(uuid4())
        now = datetime.now(timezone.utc).isoformat()
        self.connection.execute(
            """
            INSERT INTO identities
                (identity_id, name, embedding, created_at, last_seen_at,
                 identity_status)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (identity_id, name, embedding.tobytes(), now, now, status),
        )
        self.connection.commit()
        return identity_id

    # Operator enrollment: attach a supplied label to one detected face.
    def enroll(self, frame, name: str, face_index: int = 0) -> str:
        """Enroll a face under an operator-supplied label."""
        name = name.strip()
        if not name:
            raise ValueError("An identity name is required")

        faces = self.app.get(frame)
        if not faces:
            raise ValueError("No face detected")
        if face_index < 0 or face_index >= len(faces):
            raise IndexError("face_index is outside the detected face list")

        face = faces[face_index]
        score = float(face.det_score)
        if score < self.min_detection_score:
            raise ValueError(
                f"Face detection confidence too low: {score:.3f}"
            )

        return self._store_identity(
            self._embedding(face), name, "identified"
        )

    # Recognition: match known templates or optionally enroll anonymously.
    def recognize(self, frame) -> list[FaceMatch]:
        """Recognize faces; optionally give each unmatched face an anonymous ID."""
        with self._lock:
            return self._recognize_locked(frame)

    def _recognize_locked(self, frame) -> list[FaceMatch]:
        matches = []
        identities = self._stored_identities()

        for face in self.app.get(frame):
            detection_score = float(face.det_score)
            bbox = tuple(int(round(value)) for value in face.bbox[:4])

            if detection_score < self.min_detection_score:
                matches.append(
                    FaceMatch(None, None, 0.0, bbox, detection_score)
                )
                continue

            embedding = self._embedding(face)
            best = None
            best_similarity = -1.0

            for identity in identities:
                identity_id, name, known_embedding, status = identity
                if known_embedding.shape != embedding.shape:
                    continue
                similarity = float(np.dot(embedding, known_embedding))
                if similarity > best_similarity:
                    best = identity
                    best_similarity = similarity

            if best is None or best_similarity < self.threshold:
                if not self.auto_enroll_unknown:
                    matches.append(
                        FaceMatch(
                            None, None, max(best_similarity, 0.0),
                            bbox, detection_score,
                        )
                    )
                    continue

                identity_id = self._store_identity(
                    embedding, "Unidentified person", "unidentified"
                )
                identities.append(
                    (
                        identity_id,
                        "Unidentified person",
                        embedding.copy(),
                        "unidentified",
                    )
                )
                matches.append(
                    FaceMatch(
                        identity_id,
                        "Unidentified person",
                        0.0,
                        bbox,
                        detection_score,
                        identity_status="unidentified",
                        new_identity=True,
                    )
                )
                continue

            identity_id, name, _, status = best
            now = datetime.now(timezone.utc).isoformat()
            self.connection.execute(
                "UPDATE identities SET last_seen_at = ? WHERE identity_id = ?",
                (now, identity_id),
            )
            matches.append(
                FaceMatch(
                    identity_id, name, best_similarity, bbox,
                    detection_score, identity_status=status,
                )
            )

        self.connection.commit()
        return matches

    # Identity management: labels are operator-provided, never model-verified.
    def list_identities(self) -> list[dict]:
        with self._lock:
            rows = self.connection.execute(
                """
                SELECT identity_id, name, created_at, last_seen_at, identity_status
                FROM identities ORDER BY created_at
                """
            ).fetchall()
        return [
            {
                "identity_id": row[0],
                "name": row[1],
                "created_at": row[2],
                "last_seen_at": row[3],
                "identity_status": row[4],
            }
            for row in rows
        ]

    def identify(self, identity_id: str, name: str) -> bool:
        """Attach an operator-supplied name to an existing anonymous identity."""
        name = name.strip()
        if not name:
            raise ValueError("An identity name is required")
        with self._lock:
            cursor = self.connection.execute(
                """
                UPDATE identities
                SET name = ?, identity_status = 'identified'
                WHERE identity_id = ?
                """,
                (name, identity_id),
            )
            self.connection.commit()
            return cursor.rowcount > 0

    def forget(self, identity_id: str) -> bool:
        """Permanently delete an identity and its biometric template."""
        with self._lock:
            cursor = self.connection.execute(
                "DELETE FROM identities WHERE identity_id = ?",
                (identity_id,),
            )
            self.connection.commit()
            return cursor.rowcount > 0

    # Lifecycle: close only after the Eyes worker has stopped.
    def close(self):
        with self._lock:
            self.connection.close()
