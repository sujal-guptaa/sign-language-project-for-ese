"""Convert the approved ISL alphabet image archive to landmark training rows.

The archive has no signer IDs. Imported rows are kept under one external-source
group and never count as a real signer for held-out evaluation. J and Z are
skipped because a still image cannot represent their movement.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path, PurePosixPath
import tempfile
import zipfile

import numpy as np
from signml.features import normalise_landmarks

FRAME_COUNT = 30
FEATURES_PER_FRAME = 63
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
SKIP_DYNAMIC_LETTERS = {"J", "Z"}
EXTERNAL_SIGNER = "external-unattributed"
SOURCE = "ayesha-hannure/Indian-Sign-Language-dataset"


def archive_label(entry_name: str) -> str | None:
    """Read a letter label only from the archive's expected letter/image layout."""
    parts = PurePosixPath(entry_name).parts
    if len(parts) != 2:
        return None
    label = parts[0].upper()
    if len(label) != 1 or label < "A" or label > "Z":
        return None
    if Path(parts[1]).suffix.lower() not in IMAGE_SUFFIXES:
        return None
    return label


def static_pose_sequence(points: list[list[float]]) -> np.ndarray:
    """Convert one still hand pose to the trainer's 30 x 63 fixed input shape."""
    frame = normalise_landmarks(np.asarray(points, dtype=np.float32)).reshape(FEATURES_PER_FRAME)
    return np.tile(frame, FRAME_COUNT)


def main() -> None:
    import cv2
    import mediapipe as mp

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="Approved dataset_ISL.zip archive")
    parser.add_argument("--model", type=Path, default=Path("models/hand_landmarker.task"))
    parser.add_argument(
        "--output", type=Path, required=True,
        help="New JSONL path; refuses to overwrite an existing file",
    )
    args = parser.parse_args()

    if not args.archive.is_file():
        parser.error(f"dataset archive not found: {args.archive}")
    if not args.model.is_file():
        parser.error(f"MediaPipe task model not found: {args.model}")
    if args.output.exists():
        parser.error(f"refusing to overwrite existing output: {args.output}")

    counts = {chr(letter): 0 for letter in range(ord("A"), ord("Z") + 1)}
    skipped = 0
    saved = 0
    options = mp.tasks.vision.HandLandmarkerOptions(
        # Avoid platform GPU/Metal initialization: CPU inference is predictable
        # in local training jobs and is supported by the task runtime.
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(args.model),
            delegate=mp.tasks.BaseOptions.Delegate.CPU,
        ),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=1,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None

    try:
        fd, temporary_name = tempfile.mkstemp(
            prefix=f".{args.output.name}.", suffix=".partial", dir=args.output.parent
        )
        temporary_path = Path(temporary_name)
        with zipfile.ZipFile(args.archive) as archive, os.fdopen(fd, "w", encoding="utf-8") as output:
            with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
                for entry in archive.infolist():
                    label = archive_label(entry.filename)
                    if label is None:
                        continue
                    if label in SKIP_DYNAMIC_LETTERS:
                        skipped += 1
                        continue
                    # Refuse unexpectedly huge members instead of decoding a ZIP bomb.
                    if entry.file_size > 20 * 1024 * 1024:
                        skipped += 1
                        continue

                    encoded = np.frombuffer(archive.read(entry), dtype=np.uint8)
                    bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                    if bgr is None:
                        skipped += 1
                        continue
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                    if len(result.hand_landmarks) != 1:
                        skipped += 1
                        continue

                    points = [[point.x, point.y, point.z] for point in result.hand_landmarks[0]]
                    try:
                        sequence = static_pose_sequence(points)
                    except (TypeError, ValueError):
                        skipped += 1
                        continue
                    output.write(json.dumps({
                        "mode": "fingerspelling",
                        "label": label,
                        "signer": EXTERNAL_SIGNER,
                        "features": sequence.tolist(),
                        "source": SOURCE,
                    }) + "\n")
                    counts[label] += 1
                    saved += 1
            output.flush()
            os.fsync(output.fileno())

        required_static = set(counts) - SKIP_DYNAMIC_LETTERS
        missing = sorted(label for label in required_static if counts[label] == 0)
        if not saved or missing:
            parser.error(
                f"conversion incomplete; no rows saved or static labels missing: {missing}"
            )
        # Hard-link publication fails safely if another process created output meanwhile.
        os.link(temporary_path, args.output)

    except (OSError, zipfile.BadZipFile, cv2.error) as error:
        parser.error(f"could not process dataset: {error}")
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    print(f"Converted {saved} images into landmark rows at {args.output}.")
    print(f"Skipped {skipped} invalid images and J/Z still frames.")
    print("Per-letter rows:", json.dumps(counts, sort_keys=True))
    print("The source lacks signer identities and is not held-out evaluation data.")
    print("Collect real motion clips for J/Z and consented SPACE/UNKNOWN examples with capture_landmarks.py.")


if __name__ == "__main__":
    main()
