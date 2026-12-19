"""ADAM's independent Desire module."""

# Desire records need stable identifiers but no language-based representation.
from dataclasses import dataclass
from uuid import uuid4


@dataclass(frozen=True)
class Desire:
    """One thing ADAM desires, represented independently of Heart and Emotion."""

    id: str
    object: object


class DesireModule:
    """Maintain desires without deciding whether Heart agrees with them."""

    def __init__(self):
        # Active desires are kept independently from emotional and heart states.
        self._active = {}

    # Formation: record what is desired without imposing a language requirement.
    def form(self, desired_object):
        desire = Desire(id=str(uuid4()), object=desired_object)
        self._active[desire.id] = desire
        return desire

    # Release: remove a desire by its stable identifier.
    def release(self, desire_id):
        return self._active.pop(desire_id, None) is not None

    # Observation: expose a stable snapshot, not the mutable internal collection.
    def active(self):
        return tuple(self._active.values())
