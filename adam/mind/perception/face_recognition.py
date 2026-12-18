"""Persistent one-shot facial recognition for ADAM.

Face embeddings are stored locally in SQLite. Source face images are not retained.
The Buffalo_L pretrained weights are subject to InsightFace's model license.
"""
from dataclasses import dataclass
from pathlib import Path
import sqlite3
from datetime import datetime, timezone
from uuid import uuid4

import numpy as np


@dataclass(frozen=True)
class FaceMatch:
    identity_id: str | None
    name: str | None
    similarity: float
    bbox: tuple[int, int, int, int]
    detection_score: float

    @property
    def recognized(self) -> bool:
        return self.identity_id is not None


class FaceRecognizer:
    """Detect faces, enroll one observation, and recognize later observations."""

    def __init__(
        self,
        database_path: str | Path = "~/.adam/faces.sqlite3",
        threshold: float = 0.45,
        min_detection_score: float = 0.60,
        app=None,
        model_root: str | Path = "~/.insightface",
        model_name: str = "buffalo_l",
    ):
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")

        self.threshold = threshold
        self.min_detection_score = min_detection_score

        if app is None:
            # ADAM's runtime is offline. Refuse to let InsightFace silently
            # download model weights when the locally provisioned pack is absent.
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

        self.database_path = Path(database_path).expanduser()
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.database_path)
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS identities (
                identity_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                embedding BLOB NOT NULL,
                created_at TEXT NOT NULL,
                last_seen_at TEXT
            )
            """
        )
        self.connection.commit()

    @staticmethod
    def _embedding(face) -> np.ndarray:
        embedding = np.asarray(face.normed_embedding, dtype=np.float32).reshape(-1)
        norm = np.linalg.norm(embedding)
        if norm == 0:
            raise ValueError("Face model returned an empty embedding")
        return embedding / norm

    def _stored_identities(self):
        rows = self.connection.execute(
            "SELECT identity_id, name, embedding FROM identities"
        ).fetchall()
        return [
            (identity_id, name, np.frombuffer(blob, dtype=np.float32))
            for identity_id, name, blob in rows
        ]

    def enroll(self, frame, name: str, face_index: int = 0) -> str:
        """Store one detected face as a new identity and return its stable ID."""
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

        embedding = self._embedding(face)
        identity_id = str(uuid4())
        now = datetime.now(timezone.utc).isoformat()

        self.connection.execute(
            """
            INSERT INTO identities
                (identity_id, name, embedding, created_at, last_seen_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (identity_id, name, embedding.tobytes(), now, now),
        )
        self.connection.commit()
        return identity_id

    def recognize(self, frame) -> list[FaceMatch]:
        """Recognize every face in a BGR frame; unmatched faces remain unknown."""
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
            best_identity = None
            best_name = None
            best_similarity = -1.0

            for identity_id, name, known_embedding in identities:
                if known_embedding.shape != embedding.shape:
                    continue
                similarity = float(np.dot(embedding, known_embedding))
                if similarity > best_similarity:
                    best_identity = identity_id
                    best_name = name
                    best_similarity = similarity

            if best_identity is None or best_similarity < self.threshold:
                matches.append(
                    FaceMatch(
                        None,
                        None,
                        max(best_similarity, 0.0),
                        bbox,
                        detection_score,
                    )
                )
                continue

            now = datetime.now(timezone.utc).isoformat()
            self.connection.execute(
                "UPDATE identities SET last_seen_at = ? WHERE identity_id = ?",
                (now, best_identity),
            )
            matches.append(
                FaceMatch(
                    best_identity,
                    best_name,
                    best_similarity,
                    bbox,
                    detection_score,
                )
            )

        self.connection.commit()
        return matches

    def list_identities(self) -> list[dict]:
        rows = self.connection.execute(
            """
            SELECT identity_id, name, created_at, last_seen_at
            FROM identities ORDER BY created_at
            """
        ).fetchall()
        return [
            {
                "identity_id": row[0],
                "name": row[1],
                "created_at": row[2],
                "last_seen_at": row[3],
            }
            for row in rows
        ]

    def forget(self, identity_id: str) -> bool:
        """Permanently delete an enrolled identity and its biometric template."""
        cursor = self.connection.execute(
            "DELETE FROM identities WHERE identity_id = ?",
            (identity_id,),
        )
        self.connection.commit()
        return cursor.rowcount > 0

    def close(self):
        self.connection.close()
