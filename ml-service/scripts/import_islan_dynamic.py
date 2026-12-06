"""Convert the selected ISLAN J/Z motion clips into landmark training rows.

The input archive is intentionally limited to the 12 J/Z clips selected from
ISLAN V1. The source dataset is by R. Elakkiya and E. Rajalakshmi (2021), DOI
10.17632/rc349j45m5.1, licensed CC BY 4.0. Its signer identities are retained
as source metadata, while rows remain in the external-data group for evaluation.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path, PurePosixPath
import tempfile
import zipfile

import numpy as np

FRAME_COUNT = 30
FEATURES_PER_FRAME = 63
FEATURE_SIZE = FRAME_COUNT * FEATURES_PER_FRAME
EXTERNAL_SIGNER = "external-unattributed"
SOURCE = "Mendeley ISLAN V1 (CC BY 4.0; DOI 10.17632/rc349j45m5.1)"
MAX_VIDEO_BYTES = 25 * 1024 * 1024


def clip_identity(entry_name: str) -> tuple[str, str] | None:
    """Accept only selected signer/J-or-Z video paths from the small archive."""
    path = PurePosixPath(entry_name)
    if len(path.parts) != 2 or path.suffix.lower() != ".mp4":
        return None
    signer = path.parts[0]
    label = path.stem.upper()
    if signer not in {f"Signer_{number}" for number in range(1, 7)}:
        return None
    if label not in {"J", "Z"}:
        return None
    return signer, label


def resample_sequence(frames: list[np.ndarray]) -> np.ndarray:
    """Interpolate sampled frame landmarks to the fixed 30 x 63 model shape."""
    if not frames:
        raise ValueError("video contains no sampled frames")
    matrix = np.asarray(frames, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[1] != FEATURES_PER_FRAME:
        raise ValueError("sampled frames must each contain 63 finite features")
    if not np.isfinite(matrix).all():
        raise ValueError("sampled frames contain NaN or infinite features")
    positions = np.linspace(0, len(matrix) - 1, FRAME_COUNT)
    source_positions = np.arange(len(matrix))
    return np.stack(
        [np.interp(positions, source_positions, matrix[:, column])
         for column in range(FEATURES_PER_FRAME)],
        axis=1,
    )


def convert_video(
    video_path: Path,
    landmarker,
    cv2,
    mp,
    normalise_landmarks,
    timestamp_offset_ms: int,
) -> list[float]:
    """Run the shared feature transform on evenly spaced frames in one video."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError("video could not be opened")
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count < 1:
        capture.release()
        raise ValueError("video has no frames")

    indices = np.unique(
        np.linspace(0, frame_count - 1, min(FRAME_COUNT, frame_count)).round().astype(int)
    )
    sampled: list[np.ndarray] = []
    visible = 0
    try:
        for position, frame_index in enumerate(indices):
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            ok, frame = capture.read()
            if not ok:
                sampled.append(np.zeros(FEATURES_PER_FRAME, dtype=np.float32))
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                timestamp_offset_ms + position * 100,
            )
            if not result.hand_landmarks:
                sampled.append(np.zeros(FEATURES_PER_FRAME, dtype=np.float32))
                continue
            points = np.asarray(
                [[point.x, point.y, point.z] for point in result.hand_landmarks[0]],
                dtype=np.float32,
            )
            sampled.append(normalise_landmarks(points).reshape(FEATURES_PER_FRAME))
            visible += 1
    finally:
        capture.release()

    if visible < 5:
        raise ValueError(f"hand was visible in only {visible} sampled frames")
    return resample_sequence(sampled).reshape(FEATURE_SIZE).tolist()


def main() -> None:
    import cv2
    import mediapipe as mp

    from signml.features import normalise_landmarks

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="J/Z-only ISLAN clips ZIP")
    parser.add_argument("--model", type=Path, default=Path("models/hand_landmarker.task"))
    parser.add_argument(
        "--output", type=Path, required=True,
        help="New JSONL path; refuses to overwrite an existing file",
    )
    args = parser.parse_args()
    if not args.archive.is_file():
        parser.error(f"clip archive not found: {args.archive}")
    if not args.model.is_file():
        parser.error(f"MediaPipe task model not found: {args.model}")
    if args.output.exists():
        parser.error(f"refusing to overwrite existing output: {args.output}")

    counts = {"J": 0, "Z": 0}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(args.model),
            delegate=mp.tasks.BaseOptions.Delegate.CPU,
        ),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1,
    )
    temporary_output: Path | None = None
    try:
        fd, temporary_name = tempfile.mkstemp(
            prefix=f".{args.output.name}.", suffix=".partial", dir=args.output.parent
        )
        temporary_output = Path(temporary_name)
        with zipfile.ZipFile(args.archive) as archive, os.fdopen(fd, "w", encoding="utf-8") as out:
            entries: dict[tuple[str, str], zipfile.ZipInfo] = {}
            for entry in archive.infolist():
                identity = clip_identity(entry.filename)
                if identity is None:
                    continue
                if entry.file_size > MAX_VIDEO_BYTES:
                    parser.error(f"video is unexpectedly large: {entry.filename}")
                if identity in entries:
                    parser.error(f"duplicate signer/letter clip: {entry.filename}")
                entries[identity] = entry

            if not entries or not {"J", "Z"}.issubset({letter for _, letter in entries}):
                parser.error("archive must contain at least one J clip and one Z clip")

            with tempfile.TemporaryDirectory(prefix="islan-video-", dir=args.output.parent) as temp_dir:
                temp_root = Path(temp_dir)
                with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
                    for clip_index, ((source_signer, label), entry) in enumerate(sorted(entries.items())):
                        video_path = temp_root / f"{source_signer}-{label}.mp4"
                        video_path.write_bytes(archive.read(entry))
                        try:
                            features = convert_video(
                                video_path,
                                landmarker,
                                cv2,
                                mp,
                                normalise_landmarks,
                                timestamp_offset_ms=clip_index * 60_000,
                            )
                        except (ValueError, cv2.error) as error:
                            parser.error(f"could not convert {entry.filename}: {error}")
                        out.write(json.dumps({
                            "mode": "fingerspelling",
                            "label": label,
                            "signer": EXTERNAL_SIGNER,
                            "source_signer": source_signer,
                            "source": SOURCE,
                            "features": features,
                        }) + "\n")
                        counts[label] += 1
            out.flush()
            os.fsync(out.fileno())
        os.link(temporary_output, args.output)
    except (OSError, zipfile.BadZipFile, cv2.error) as error:
        parser.error(f"could not process ISLAN clips: {error}")
    finally:
        if temporary_output is not None:
            temporary_output.unlink(missing_ok=True)

    print(f"Converted {sum(counts.values())} clips into landmark rows at {args.output}.")
    print("Per-letter clips:", json.dumps(counts, sort_keys=True))
    print("Only the selected J/Z videos were imported; other letters remain from the GitHub source.")


if __name__ == "__main__":
    main()
