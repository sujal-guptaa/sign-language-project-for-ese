"""Collect consented landmark sequences from a local webcam (never save video)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from signml.features import normalise_landmarks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("words", "fingerspelling"), default="words")
    parser.add_argument("--label", required=True, help="A word gloss, A-Z, SPACE, or UNKNOWN depending on --mode")
    parser.add_argument("--signer", required=True, help="Anonymous signer code, e.g. S01")
    parser.add_argument("--consent-confirmed", action="store_true", help="Confirm the signer agreed to landmark collection")
    parser.add_argument("--output", type=Path, default=Path("data/landmarks.jsonl"))
    parser.add_argument("--model", type=Path, default=Path("models/hand_landmarker.task"))
    parser.add_argument("--samples", type=int, default=25, help="Number of recorded examples")
    parser.add_argument("--clip-seconds", type=float, default=2.0)
    parser.add_argument("--frames", type=int, default=30, help="Fixed sequence length after resampling")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()
    if not args.consent_confirmed:
        parser.error("obtain the signer's informed consent, then pass --consent-confirmed")
    vocabulary_file = Path(__file__).resolve().parents[2] / "contracts/sign-vocabulary.v1.json"
    vocabulary = json.loads(vocabulary_file.read_text(encoding="utf-8"))
    if args.mode == "words":
        allowed_labels = [*vocabulary["labels"], vocabulary["reject_class"]]
    else:
        allowed_labels = [*vocabulary["input_modes"]["FINGERSPELLING"]["alphabet"], "SPACE", vocabulary["reject_class"]]
    if args.label not in allowed_labels:
        parser.error(f"unknown label {args.label!r}; use one of the supported labels or UNKNOWN from {vocabulary_file}")
    if args.frames < 1 or args.samples < 1 or args.clip_seconds <= 0:
        parser.error("frames, samples, and clip duration must all be positive")
    if not args.model.is_file():
        parser.error(f"MediaPipe model file not found: {args.model} (see ml-service/README.md)")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.model)),
        num_hands=1,
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
    )
    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        raise RuntimeError("Could not open webcam; check OS camera permission and --camera")

    saved = 0
    recording: list[list[float]] | None = None
    recording_started = 0.0
    try:
        with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker, args.output.open("a", encoding="utf-8") as out:
            while saved < args.samples:
                ok, frame = camera.read()
                if not ok:
                    raise RuntimeError("Webcam stopped returning frames")
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = landmarker.detect_for_video(image, int(time.monotonic() * 1000))
                now = time.monotonic()
                if recording is not None:
                    if result.hand_landmarks:
                        raw = [[p.x, p.y, p.z] for p in result.hand_landmarks[0]]
                        recording.append(normalise_landmarks(raw).reshape(-1).tolist())
                    else:
                        recording.append([0.0] * 63)
                    elapsed = now - recording_started
                    cv2.putText(frame, f"Recording {elapsed:.1f}/{args.clip_seconds:.1f}s", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 220, 40), 2)
                    if elapsed >= args.clip_seconds:
                        if sum(any(value != 0 for value in row) for row in recording) >= 5:
                            # Resampling makes sign speed less sensitive to webcam frame rate.
                            positions = np.linspace(0, len(recording) - 1, args.frames)
                            sequence = np.stack([
                                np.interp(positions, np.arange(len(recording)), np.asarray(recording)[:, column])
                                for column in range(63)
                            ], axis=1)
                            out.write(json.dumps({"mode": args.mode, "label": args.label, "signer": args.signer, "features": sequence.reshape(-1).tolist()}) + "\n")
                            out.flush()
                            saved += 1
                            print(f"Saved sequence {saved}/{args.samples}")
                        else:
                            print("Skipped clip: hand was not visible long enough")
                        recording = None
                else:
                    cv2.putText(frame, f"{args.label}  {saved}/{args.samples}  press S to record, Q to stop", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (40, 220, 40), 2)
                cv2.imshow("Landmark collection - no video is saved", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if recording is None and key == ord("s") and saved < args.samples:
                    recording = []
                    recording_started = now
    finally:
        camera.release()
        cv2.destroyAllWindows()
    print(f"Saved {saved} landmark samples to {args.output}; raw frames were not stored.")


if __name__ == "__main__":
    main()
