"""Public import surface for ADAM's auditory organ."""

# Export the organ and its speech observation contract.
from adam.ears.ears import Ears, SpeechObservation

__all__ = ["Ears", "SpeechObservation"]
