"""Persistent facial recognition, numbered identities, and reference images.

Face embeddings and one first-detection reference image are stored per identity.
A label is not proof of a real-world identity. Buffalo_L pretrained weights
have separate licensing terms; review them before commercial use.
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
    person_number: int | None = None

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
                identity_status TEXT NOT NULL DEFAULT 'identified',
                person_number INTEGER,
                face_image BLOB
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
        if "person_number" not in columns:
            self.connection.execute(
                "ALTER TABLE identities ADD COLUMN person_number INTEGER"
            )
        if "face_image" not in columns:
            self.connection.execute(
                "ALTER TABLE identities ADD COLUMN face_image BLOB"
            )

        # Allocate numbers centrally so deleting an identity never reuses one.
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS identity_sequence (
                singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                next_number INTEGER NOT NULL
            )
            """
        )
        legacy = self.connection.execute(
            "SELECT identity_id FROM identities "
            "WHERE person_number IS NULL ORDER BY created_at, rowid"
        ).fetchall()
        for (identity_id,) in legacy:
            number = self.connection.execute(
                "SELECT COALESCE(MAX(person_number), 0) + 1 FROM identities"
            ).fetchone()[0]
            self.connection.execute(
                "UPDATE identities SET person_number = ? WHERE identity_id = ?",
                (number, identity_id),
            )

        # Remove old synthetic labels; an unknown person's name stays unset.
        self.connection.execute(
            "UPDATE identities SET name = '' WHERE "
            "name = 'Unidentified person' OR name GLOB 'Person #[0-9]*'"
        )
        next_number = self.connection.execute(
            "SELECT COALESCE(MAX(person_number), 0) + 1 FROM identities"
        ).fetchone()[0]
        self.connection.execute(
            "INSERT INTO identity_sequence (singleton, next_number) VALUES (1, ?) "
            "ON CONFLICT(singleton) DO UPDATE SET "
            "next_number = MAX(identity_sequence.next_number, excluded.next_number)",
            (next_number,),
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
            "SELECT identity_id, name, embedding, identity_status, person_number "
            "FROM identities"
        ).fetchall()
        return [
            (
                identity_id,
                name,
                np.frombuffer(blob, dtype=np.float32),
                status,
                person_number,
            )
            for identity_id, name, blob, status, person_number in rows
        ]

    # Save a padded crop of the first detected face as a JPEG reference image.
    @staticmethod
    def _capture_face_image(frame, bbox):
        try:
            import cv2

            if frame is None or not hasattr(frame, "shape") or len(frame.shape) < 2:
                return None
            height, width = frame.shape[:2]
            x1, y1, x2, y2 = (int(value) for value in bbox)
            pad_x = max(1, int((x2 - x1) * 0.20))
            pad_y = max(1, int((y2 - y1) * 0.20))
            x1, y1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
            x2, y2 = min(width, x2 + pad_x), min(height, y2 + pad_y)
            if x2 <= x1 or y2 <= y1:
                return None
            ok, encoded = cv2.imencode(
                ".jpg", frame[y1:y2, x1:x2],
                [cv2.IMWRITE_JPEG_QUALITY, 90],
            )
            return encoded.tobytes() if ok else None
        except (ImportError, TypeError, ValueError, AttributeError):
            return None

    # Allocate a permanent number and store the identity and reference together.
    def _store_identity(self, embedding, name, status, frame=None, bbox=None):
        with self._lock:
            return self._insert_identity(embedding, name, status, frame, bbox)

    def _insert_identity(self, embedding, name, status, frame=None, bbox=None):
        identity_id = str(uuid4())
        now = datetime.now(timezone.utc).isoformat()
        number = self.connection.execute(
            "SELECT next_number FROM identity_sequence WHERE singleton = 1"
        ).fetchone()[0]
        self.connection.execute(
            "UPDATE identity_sequence SET next_number = ? WHERE singleton = 1",
            (number + 1,),
        )
        # The number is metadata, not a substitute for a person's name.
        if not name:
            name = ""
        face_image = (
            self._capture_face_image(frame, bbox)
            if frame is not None and bbox is not None else None
        )
        self.connection.execute(
            """
            INSERT INTO identities
                (identity_id, name, embedding, created_at, last_seen_at,
                 identity_status, person_number, face_image)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                identity_id, name, embedding.tobytes(), now, now, status,
                number, face_image,
            ),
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

        bbox = tuple(int(round(value)) for value in face.bbox[:4])
        return self._store_identity(
            self._embedding(face), name, "identified", frame, bbox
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
                identity_id, name, known_embedding, status, person_number = identity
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
                    embedding, None, "unidentified", frame, bbox
                )
                name, person_number = self.connection.execute(
                    "SELECT name, person_number FROM identities WHERE identity_id = ?",
                    (identity_id,),
                ).fetchone()
                identities.append(
                    (identity_id, name, embedding.copy(), "unidentified", person_number)
                )
                matches.append(
                    FaceMatch(
                        identity_id, name or None, 0.0, bbox, detection_score,
                        identity_status="unidentified",
                        new_identity=True,
                        person_number=person_number,
                    )
                )
                continue

            identity_id, name, _, status, person_number = best
            now = datetime.now(timezone.utc).isoformat()

            # Backfill a reference image for identities created before image capture existed.
            has_image = self.connection.execute(
                "SELECT face_image IS NOT NULL FROM identities WHERE identity_id = ?",
                (identity_id,),
            ).fetchone()[0]
            if not has_image:
                reference_image = self._capture_face_image(frame, bbox)
                if reference_image is not None:
                    self.connection.execute(
                        "UPDATE identities SET face_image = ? WHERE identity_id = ? "
                        "AND face_image IS NULL",
                        (reference_image, identity_id),
                    )

            self.connection.execute(
                "UPDATE identities SET last_seen_at = ? WHERE identity_id = ?",
                (now, identity_id),
            )
            matches.append(
                FaceMatch(
                    identity_id, name or None, best_similarity, bbox,
                    detection_score, identity_status=status,
                    person_number=person_number,
                )
            )

        self.connection.commit()
        return matches

    # Identity management: labels are operator-provided, never model-verified.
    def list_identities(self) -> list[dict]:
        with self._lock:
            rows = self.connection.execute(
                """
                SELECT identity_id, name, created_at, last_seen_at,
                       identity_status, person_number, face_image IS NOT NULL
                FROM identities ORDER BY person_number
                """
            ).fetchall()
        return [
            {
                "identity_id": row[0],
                "name": row[1] or None,
                "created_at": row[2],
                "last_seen_at": row[3],
                "identity_status": row[4],
                "person_number": row[5],
                "has_reference_image": bool(row[6]),
            }
            for row in rows
        ]

    # Retrieve the single stored reference image for an identity.
    def get_reference_image(self, identity_id: str) -> bytes | None:
        with self._lock:
            row = self.connection.execute(
                "SELECT face_image FROM identities WHERE identity_id = ?",
                (identity_id,),
            ).fetchone()
            return row[0] if row else None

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
