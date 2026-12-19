# ADAM's eyes

The eyes continuously sample visual input but only report changes that matter
to the rest of ADAM. The first implementation uses persistent face recognition
to report when a known identity appears or disappears. It requires three
consecutive frames by default before confirming either event, reducing false
changes caused by a brief missed detection or a one-frame false match. Set
`confirm_frames` when constructing `Eyes` to change this threshold.

Unknown faces are currently ignored; object recognition, motion understanding,
and richer scene observations are future capabilities.

## Use

```python
from adam.eyes import Eyes


def receive(observation):
    print(
        observation.change,
        observation.entity.label,
        observation.entity.identity_id,
    )


eyes = Eyes(source="camera_0", frame_interval=0.25, confirm_frames=3)
try:
    eyes.run(receive, camera=0)
except KeyboardInterrupt:
    eyes.stop()
finally:
    eyes.shutdown()
```

A frame can also be supplied directly with `process_frame(frame)`. It returns
a list of `VisualObservation` events and returns an empty list when the
recognized people in view have not changed or an event has not yet been
confirmed.

The eyes do not make claims about a person's real-world identity. A label is
the name supplied when an embedding is enrolled; it is not verified by the
model. For example, if an image of Barack Obama is enrolled with the label
"Noah", a successful match means only that the face resembles that enrolled
image. Correct an incorrect label by forgetting that enrollment and enrolling
the intended identity with an accurate label.

The current implementation recognizes enrolled faces only. It does not yet
recognize arbitrary objects or understand full scenes.
