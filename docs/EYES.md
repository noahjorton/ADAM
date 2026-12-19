# ADAM's eyes

Eyes samples visual input and emits confirmed face appearance/disappearance
events. By default, an event requires three consecutive frames, reducing
one-frame false matches and brief missed detections.

When Eyes creates its own Buffalo_L FaceRecognizer, unknown faces that pass
the detection-quality threshold are automatically assigned persistent,
anonymous identity IDs. Their embeddings are stored locally in
`~/.adam/faces.sqlite3`; source images are not retained. Later encounters
that match an anonymous identity reuse its ID. A human can attach a label with
`FaceRecognizer.identify(identity_id, name)`. This records an operator-supplied
label; it does not verify the person's real-world identity.

## Connecting Eyes to memory

The existing Knowledge engine is the memory store. VisualMemory is the bridge
that records each confirmed appearance and disappearance as a separate
episodic memory and links encounters belonging to the same face identity.
It does not automatically create beliefs about who someone is.

```python
from adam.eyes import Eyes
from adam.mind.memory.visual_memory import VisualMemory

visual_memory = VisualMemory()
eyes = Eyes(source="camera_0")

try:
    eyes.run(visual_memory.observe, camera=0)
except KeyboardInterrupt:
    eyes.stop()
finally:
    eyes.shutdown()
```

You can inspect the recorded encounters:

```python
identity_id = "the-identity-id-from-an-observation"
memory_ids = visual_memory.encounters(identity_id)
for memory_id in memory_ids:
    print(visual_memory.knowledge.recall(memory_id))
```

Eyes remains independent of Mind and Knowledge. The callback is the current
integration seam; ADAM does not yet have a general shared-memory event bus.
A future asynchronous organ-to-organ transport can carry the same
VisualObservation contract without changing the memory record format.

## Camera dependency

Camera operation requires OpenCV (`opencv-python`). It is already listed in
the repository's `requirements.txt`. Install project dependencies in the
Python environment selected by VS Code, then select that same interpreter in
Pylance.

## Limits

Face similarity is not a probability and cannot prove a person's identity.
An anonymous identity means only that the system has stored and later matched
a face embedding. Similar-looking people can be confused, and one poor-quality
detection can create a provisional record. Buffalo_L pretrained weights have
licensing terms separate from the open-source code; review them before
commercial use.
