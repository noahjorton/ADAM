# ADAM's eyes

Eyes samples visual input and reports a newly enrolled face immediately as a
`detected` observation. Stable `appeared` and `disappeared` events require three
consecutive frames by default, reducing one-frame presence changes and brief
missed detections. This means even a brief first sighting is recorded, while
ADAM waits for repeated frames before treating the person as stably present.

When Eyes creates its own Buffalo_L FaceRecognizer, unknown faces that pass
the detection-quality threshold are automatically assigned persistent,
anonymous identity IDs. Their embeddings are stored locally in
`~/.adam/faces.sqlite3`; source images are not retained. Later encounters
that match an anonymous identity reuse its ID. A human can attach a label with
`FaceRecognizer.identify(identity_id, name)`. This records an operator-supplied
label; it does not verify the person's real-world identity.

## Runtime integration and durable memory

ADAMCore initializes Mind, then starts Eyes on a separate worker thread. Mind
owns one Knowledge instance and a VisualMemory faculty. The worker passes
confirmed observations to VisualMemory; SQLite access is synchronized so the
recognizer and memory callback can safely run outside the main thread.

Visual encounters are stored in `~/.adam/visual_memory.sqlite3` and reloaded
into Knowledge when ADAM starts again. Face templates remain separate in
`~/.adam/faces.sqlite3`.

Start the integrated runtime with `python main.py`. If the face model or camera
is unavailable, Mind still starts and the error is recorded by ADAMCore.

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
