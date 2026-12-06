"""Pure landmark transforms shared by training and browser inference."""

from __future__ import annotations

import numpy as np


def normalise_landmarks(landmarks: np.ndarray) -> np.ndarray:
    """Return wrist-relative, scale-normalised 21x3 hand landmarks.

    Keeping this function free of camera, file, and framework code makes the
    exact same transform easy to port to TypeScript for live inference.
    """
    points = np.asarray(landmarks, dtype=np.float32)
    if points.shape != (21, 3):
        raise ValueError(f"expected landmark shape (21, 3), got {points.shape}")
    if not np.isfinite(points).all():
        raise ValueError("landmarks must contain only finite values")

    relative = points - points[0]  # Wrist is the stable origin for the hand.
    scale = float(np.linalg.norm(relative, axis=1).max())
    if scale <= np.finfo(np.float32).eps:
        raise ValueError("landmarks have no measurable hand size")
    return relative / scale
