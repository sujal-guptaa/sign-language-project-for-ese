# ML service and sign prototype

The first milestone is a local ISL landmark prototype. MediaPipe detects a hand;
`signml.features.normalise` converts each frame's 21 points to wrist-relative,
scale-free coordinates; a small scikit-learn MLP classifies a short sequence so
moving signs are not reduced to a single frozen hand pose. Webcam frames stay in
memory and are never written or sent to a server. Only labelled landmark
sequences are saved by the explicit collection command.

This is a limited-vocabulary writing aid, not a sign-language interpreter. A
prediction is only a candidate; low confidence is displayed as **Unclear**.
The browser must still let the user edit the text and explicitly submit it.

## Prototype workflow

From this directory, create a Python 3.12 environment and install the package:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Download the official MediaPipe Hand Landmarker task model from the
[MediaPipe Hand Landmarker guide](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/python)
and save it as `models/hand_landmarker.task`. Keep that model file out of Git.

The 20 English glosses are listed in `../contracts/sign-vocabulary.v1.json`.
Before collecting data, have a fluent ISL signer review the actual forms and any
regional variants. Collect about 25 short examples for every gloss from at least
three consenting signers; use anonymous codes, not names. Collect at least 25
`UNKNOWN` examples per signer, using hand movements outside the supported
vocabulary. This reject class helps avoid confidently labeling every hand shape
as one of the 20 supported signs. Repeat this command for every signer and gloss:

```bash
python scripts/capture_landmarks.py --signer S01 --label HELLO --samples 25 --consent-confirmed
```

In the webcam window, press `S` before each example and perform the sign during
the two-second capture. Each clip is resampled to 30 frames. Do not hold every
sign still: the sequence is intended to preserve its movement.

The collector records only normalised sequences, label, and anonymous signer
code in `data/landmarks.jsonl`.
It does not store raw video. Keep that local data private and delete it when the
prototype no longer needs it.

Hold one signer out of training to get a more honest estimate of performance:

```bash
python scripts/train_baseline.py --test-signer S03
python scripts/live_predict.py --threshold 0.65
```

The held-out signer must have examples of all 20 signs and the `UNKNOWN` reject
class, as must the training signers. `artifacts/` and `data/` are local-only; do not commit them. The default
confidence threshold is a prototype setting and must be tuned using held-out
signers before a public demo.

## Boundaries

- `features/` contains pure numerical code; no camera, filesystem, network, or
  framework access belongs there.
- `scripts/` is a local developer tool boundary for camera capture and training.
- This milestone does not add an ML HTTP service or connect the frontend to
  Python. Live production recognition remains in the browser as documented in
  the architecture decisions.
- The shared normalisation fixture under `../contracts/fixtures/` is the contract
  for the browser implementation so Python and TypeScript use identical math.
