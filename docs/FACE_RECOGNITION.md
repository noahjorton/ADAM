# Buffalo_L face recognition

ADAM's face-recognition faculty uses InsightFace's `buffalo_l` model pack for
face detection and embedding extraction. It stores embeddings—not source
camera images—in a local SQLite database at `~/.adam/faces.sqlite3`.

## Install

From the repository root, in the Python environment used by ADAM:

```bash
python -m pip install -r requirements-face-recognition.txt
```

## Provision the model pack

ADAM's runtime must not download model weights. Download the official
`buffalo_l.zip` asset from the
[InsightFace model-zoo release](https://github.com/deepinsight/insightface/releases/tag/model-zoo)
on a machine with internet access. Extract it so the ONNX files are located
under:

```
~/.insightface/models/buffalo_l/
```

The directory must contain the model pack's `.onnx` files. Copy the extracted
directory to ADAM's runtime machine if it is air-gapped.

**License:** InsightFace's pretrained model packs, including Buffalo_L, are
provided for non-commercial research purposes only. The InsightFace Python
package's MIT license does not change the model weights' separate license.
Do not use these pretrained weights for commercial deployment without
separately obtaining appropriate rights. See the
[official model-zoo license notice](https://github.com/deepinsight/insightface/blob/master/model_zoo/README.md).

## Run

Start the webcam demo from the repository root:

```bash
python -m adam.mind.perception.face_recognition_demo
```

Press `E` when exactly one face is visible, enter its name, and ADAM enrolls
that observation. Subsequent frames are compared against the persistent
embedding. Press `Q` to quit.

The similarity threshold is configurable on `FaceRecognizer`; the current
default is a starting point, not a validated security threshold. Calibrate it
against representative consenting participants and unknown faces before
relying on identity matches. A face match is not proof of a person's identity.

## Tests

The unit tests use a fake face-analysis backend, so they do not need a webcam or
downloaded model weights:

```bash
python -m unittest discover -s tests -v
```
