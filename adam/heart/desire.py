"""Desire as a faculty within ADAM's Heart."""

from dataclasses import dataclass
from uuid import uuid4


@dataclass(frozen=True)
class Desire:
    """One thing ADAM desires, represented without requiring language."""

    id: str
    object: object


class DesireModule:
    """Maintain desires as one distinguishable activity of the Heart."""

    def __init__(self):
        self._active = {}

    def form(self, desired_object):
        desire = Desire(id=str(uuid4()), object=desired_object)
        self._active[desire.id] = desire
        return desire

    def release(self, desire_id):
        return self._active.pop(desire_id, None) is not None

    def active(self):
        return tuple(self._active.values())
}
