"""ADAM's visual organ.

Eyes detects faces, immediately reports newly enrolled identities, and emits
confirmed appearance/disappearance observations.
It does not own memory or knowledge; observations are handed to downstream
faculties through the callback supplied to run().
"""
from dataclasses import dataclass
from datetime import datetime, timezone
from threading import Event
from typing import Callable


# Observation data contracts: normalized entities and timestamped changes.
@dataclass(frozen=True)
class VisualEntity:
    entity_type: str
    identity_id: str
    label: str
    similarity: float
    bbox: tuple[int, int, int, int]
    detection_score: float
    identity_status: str = "identified"
    new_identity: bool = False
    person_number: int | None = None


@dataclass(frozen=True)
class VisualObservation:
    timestamp: str
    source: str
    change: str
    entity: VisualEntity


# Sensory organ: frame processing is separate from Mind's memory faculties.
class Eyes:
    """Continuously inspect frames and report confirmed identity changes.

    Unknown faces are automatically enrolled as anonymous identities when
    Eyes creates its own FaceRecognizer. Injected recognizers retain their
    configured behavior, which keeps model choice and testing independent.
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
        if (
            not isinstance(confirm_frames, int)
            or isinstance(confirm_frames, bool)
            or confirm_frames < 1
        ):
            raise ValueError("confirm_frames must be a positive integer")

        self._owns_recognizer = recognizer is None
        if recognizer is None:
            from adam.mind.perception.face_recognition import FaceRecognizer
            recognizer = FaceRecognizer(auto_enroll_unknown=True)

        self.recognizer = recognizer
        self.source = source
        self.frame_interval = frame_interval
        self.confirm_frames = confirm_frames
        self._visible: dict[str, VisualEntity] = {}
        self._present_streak: dict[str, int] = {}
        self._missing_streak: dict[str, int] = {}
        self._pending_entities: dict[str, VisualEntity] = {}
        self._stop_event = Event()

    # Conversion: translate model output into ADAM's visual vocabulary.
    @staticmethod
    def _entity(match) -> VisualEntity:
        return VisualEntity(
            entity_type="person",
            identity_id=match.identity_id,
            label=match.name or "Unidentified person",
            similarity=float(match.similarity),
            bbox=tuple(match.bbox),
            detection_score=float(match.detection_score),
            identity_status=getattr(match, "identity_status", "identified"),
            new_identity=bool(getattr(match, "new_identity", False)),
            person_number=getattr(match, "person_number", None),
        )

    # Temporal filtering: confirm stable appearances and disappearances.
    def process_frame(self, frame) -> list[VisualObservation]:
        """Process one BGR frame; report new detections and confirmed presence changes."""
        current = {}
        for match in self.recognizer.recognize(frame):
            if not match.recognized:
                continue
            entity = self._entity(match)
            current[entity.identity_id] = entity

        now = datetime.now(timezone.utc).isoformat()
        observations = []

        for identity_id, entity in current.items():
            # Record first-time identities immediately, even before stable presence.
            if entity.new_identity:
                observations.append(
                    VisualObservation(now, self.source, "detected", entity)
                )
            self._missing_streak.pop(identity_id, None)

            if identity_id in self._visible:
                self._visible[identity_id] = entity
                continue

            previous = self._pending_entities.get(identity_id)
            if previous and previous.new_identity:
                entity = VisualEntity(
                    **{
                        **entity.__dict__,
                        "new_identity": True,
                    }
                )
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

        for identity_id in list(self._present_streak):
            if identity_id not in current:
                self._present_streak.pop(identity_id, None)
                self._pending_entities.pop(identity_id, None)

        return observations

    # Acquisition loop: capture frames and publish observations by callback.
    def run(self, on_observation: Callable[[VisualObservation], None], camera=0):
        """Read camera frames until stop() is called; callback on confirmed changes."""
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

    # Lifecycle controls: request stop and release owned model resources.
    def stop(self):
        """Request that a running camera loop stop."""
        self._stop_event.set()

    def shutdown(self):
        self.stop()
        if self._owns_recognizer:
            self.recognizer.close()
