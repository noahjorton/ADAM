"""Bridge visual observations into ADAM's existing Knowledge memory store.

Eyes remains independent: pass VisualMemory.observe as its observation
callback. Every confirmed appearance/departure becomes an episodic memory.
Repeated encounters with one face identity are linked, but no identity claim
or belief is automatically created.
"""
from uuid import uuid4

from adam.mind.knowledge.knowledge import Knowledge


class VisualMemory:
    def __init__(self, knowledge: Knowledge | None = None):
        self.knowledge = knowledge if knowledge is not None else Knowledge()
        self._last_memory_by_identity: dict[str, str] = {}
        self._memory_ids_by_identity: dict[str, list[str]] = {}

    def observe(self, observation) -> str:
        """Record a VisualObservation and link it to prior encounters."""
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
                "label": entity.label,
                "identity_status": getattr(
                    entity, "identity_status", "identified"
                ),
                "new_identity": bool(
                    getattr(entity, "new_identity", False)
                ),
                "similarity": float(entity.similarity),
                "bbox": list(entity.bbox),
                "detection_score": float(entity.detection_score),
            },
        }
        self.knowledge.remember(memory_id, information)

        identity_id = entity.identity_id
        previous_memory_id = self._last_memory_by_identity.get(identity_id)
        if previous_memory_id is not None:
            self.knowledge.relate_memories(
                previous_memory_id,
                memory_id,
                "same_face_identity_encounter",
            )

        self._last_memory_by_identity[identity_id] = memory_id
        self._memory_ids_by_identity.setdefault(identity_id, []).append(
            memory_id
        )
        return memory_id

    def encounters(self, identity_id: str) -> list[str]:
        """Return memory IDs recorded for one face identity."""
        return list(self._memory_ids_by_identity.get(identity_id, ()))
