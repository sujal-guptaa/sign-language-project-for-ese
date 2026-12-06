"""Run the collected baseline locally and show uncertain predictions as unclear."""

from __future__ import annotations

import argparse
from collections import deque
import time
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import numpy as np

from signml.features import normalise_landmarks

STABLE_PREDICTIONS_REQUIRED = 8
SPACE_PREDICTIONS_REQUIRED = 12


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("words", "fingerspelling"), default="words")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--hand-model", type=Path, default=Path("models/hand_landmarker.task"))
    parser.add_argument("--threshold", type=float, default=0.65)
    parser.add_argument("--frames", type=int, default=30)
    args = parser.parse_args()
    if not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be between 0 and 1")
    if args.frames < 1:
        parser.error("--frames must be positive")
    if args.model is None:
        model_name = "word-signs" if args.mode == "words" else "fingerspelling"
        args.model = Path("artifacts") / f"{model_name}.joblib"
    if not args.model.is_file() or not args.hand_model.is_file():
        parser.error("train a classifier and download the MediaPipe hand model first; see ml-service/README.md")

    bundle = joblib.load(args.model)
    classifier, labels = bundle["classifier"], bundle["labels"]
    if bundle["feature_size"] != args.frames * 63:
        parser.error(f"model expects {bundle['feature_size']} features; --frames {args.frames} produces {args.frames * 63}")
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.hand_model)),
        num_hands=1,
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
    )
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise RuntimeError("Could not open webcam; check OS camera permission")
    window: deque[list[float]] = deque(maxlen=args.frames)
    stable_label: int | None = None
    stable_count = 0
    locked = False
    last_hand_seen = time.monotonic()
    try:
        with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, frame = camera.read()
                if not ok:
                    raise RuntimeError("Webcam stopped returning frames")
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                result = landmarker.detect_for_video(image, int(time.monotonic() * 1000))
                text = "No hand detected"
                if result.hand_landmarks:
                    raw = [[p.x, p.y, p.z] for p in result.hand_landmarks[0]]
                    window.append(normalise_landmarks(raw).reshape(-1).tolist())
                    last_hand_seen = time.monotonic()
                    if len(window) < args.frames:
                        text = f"Tracking sequence {len(window)}/{args.frames}"
                    else:
                        vector = np.asarray(window, dtype=np.float32).reshape(1, -1)
                        probabilities = classifier.predict_proba(vector)[0]
                        best = int(probabilities.argmax())
                        confidence = float(probabilities[best])
                        if locked and stable_label is not None:
                            text = f"Recognized: {labels[stable_label]}"
                        elif confidence < args.threshold or labels[best] == "UNKNOWN":
                            stable_label, stable_count = None, 0
                            text = f"Unclear  {confidence:.0%}"
                        else:
                            if best == stable_label:
                                stable_count += 1
                            else:
                                stable_label, stable_count = best, 1
                            required_count = (
                                SPACE_PREDICTIONS_REQUIRED
                                if labels[best] == "SPACE"
                                else STABLE_PREDICTIONS_REQUIRED
                            )
                            if stable_count >= required_count:
                                locked = True
                                text = f"Recognized: {labels[best]}  {confidence:.0%}"
                            else:
                                text = f"Hold sign steady {stable_count}/{required_count}  {confidence:.0%}"
                elif time.monotonic() - last_hand_seen > 0.35:
                    # Requiring hands down between signs prevents a held pose
                    # from being appended to the draft repeatedly.
                    window.clear()
                    stable_label, stable_count, locked = None, 0, False
                cv2.putText(frame, text, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (30, 220, 30), 2)
                cv2.putText(frame, "q to quit", (12, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1)
                cv2.imshow("Sign prototype - local webcam only", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
