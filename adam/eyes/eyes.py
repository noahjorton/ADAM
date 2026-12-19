"""ADAM's visual organ: continuous input with change-based reporting.

The eyes sample frames continuously, but emit observations only after a
recognized identity has consistently entered or left the visual field.
Per-frame detections are not forwarded to the rest of ADAM.
"""
from dataclasses import dataclass
from datetime import datetime, timezone
from threading import Event
from typing import Callable


@dataclass(frozen=True)
class VisualEntity:
    entity_type: str
    identity_id: str
    label: str
    similarity: float
    bbox: tuple[int, int, int, int]
    detection_score: float


@dataclass(frozen=True)
class VisualObservation:
    timestamp: str
    source: str
    change: str
    entity: VisualEntity


class Eyes:
    """Continuously inspect frames and report confirmed identity changes.

    A recognizer is injected so the eyes do not depend on a particular model.
    When omitted, the Buffalo_L FaceRecognizer is initialized lazily.
    """

    def __init__(
        self,
        recognizer=None,
        source: str = "camera_0",
        frame_interval: float = 0.25,
        confirm_frames: int = 3,
    ):
        if frame_interval < 0:
            raise ValueError("frame_interval cannot be negative")
        if not isinstance(confirm_frames, int) or isinstance(confirm_frames, bool) or confirm_frames < 1:
            raise ValueError("confirm_frames must be a positive integer")

        self._owns_recognizer = recognizer is None
        if recognizer is None:
            from adam.mind.perception.face_recognition import FaceRecognizer
            recognizer = FaceRecognizer()

        self.recognizer = recognizer
        self.source = source
        self.frame_interval = frame_interval
        self.confirm_frames = confirm_frames
        self._visible: dict[str, VisualEntity] = {}
        self._present_streak: dict[str, int] = {}
        self._missing_streak: dict[str, int] = {}
        self._pending_entities: dict[str, VisualEntity] = {}
        self._stop_event = Event()

    @staticmethod
    def _entity(match) -> VisualEntity:
        return VisualEntity(
            entity_type="person",
            identity_id=match.identity_id,
            label=match.name,
            similarity=float(match.similarity),
            bbox=tuple(match.bbox),
            detection_score=float(match.detection_score),
        )

    def process_frame(self, frame) -> list[VisualObservation]:
        """Process one BGR frame; report only confirmed appearances/departures."""
        current = {}
        for match in self.recognizer.recognize(frame):
            if not match.recognized:
                continue
            current[match.identity_id] = self._entity(match)

        now = datetime.now(timezone.utc).isoformat()
        observations = []

        for identity_id, entity in current.items():
            self._missing_streak.pop(identity_id, None)

            if identity_id in self._visible:
                # Keep the latest position and confidence for a later departure event.
                self._visible[identity_id] = entity
                continue

            self._present_streak[identity_id] = (
                self._present_streak.get(identity_id, 0) + 1
            )
            self._pending_entities[identity_id] = entity

            if self._present_streak[identity_id] >= self.confirm_frames:
                self._visible[identity_id] = entity
                self._present_streak.pop(identity_id, None)
                self._pending_entities.pop(identity_id, None)
                observations.append(
                    VisualObservation(now, self.source, "appeared", entity)
                )

        for identity_id, entity in list(self._visible.items()):
            if identity_id in current:
                continue

            self._missing_streak[identity_id] = (
                self._missing_streak.get(identity_id, 0) + 1
            )
            if self._missing_streak[identity_id] >= self.confirm_frames:
                observations.append(
                    VisualObservation(now, self.source, "disappeared", entity)
                )
                self._visible.pop(identity_id, None)
                self._missing_streak.pop(identity_id, None)

        # A face that flickers in and out before confirmation never becomes visible.
        for identity_id in list(self._present_streak):
            if identity_id not in current:
                self._present_streak.pop(identity_id, None)
                self._pending_entities.pop(identity_id, None)

        return observations

    def run(
        self,
        on_observation: Callable[[VisualObservation], None],
        camera=0,
    ):
        """Read camera frames until stop() is called; callback only on changes."""
        import time
        import cv2

        capture = camera if hasattr(camera, "read") else cv2.VideoCapture(camera)
        owns_capture = capture is not camera
        if not capture.isOpened():
            if owns_capture:
                capture.release()
            raise RuntimeError(f"Could not open visual source: {camera}")

        self._stop_event.clear()
        next_frame_at = 0.0
        try:
            while not self._stop_event.is_set():
                now = time.monotonic()
                if now < next_frame_at:
                    self._stop_event.wait(next_frame_at - now)
                    continue

                ok, frame = capture.read()
                if not ok:
                    break

                for observation in self.process_frame(frame):
                    on_observation(observation)

                next_frame_at = time.monotonic() + self.frame_interval
        finally:
            if owns_capture:
                capture.release()

    def stop(self):
        """Request that a running camera loop stop."""
        self._stop_event.set()

    def shutdown(self):
        self.stop()
        if self._owns_recognizer:
            self.recognizer.close()
