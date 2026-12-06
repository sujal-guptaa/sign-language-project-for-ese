"""PURE functions (numpy in, numpy out): landmark normalisation, augmentation. No I/O, no frameworks."""
"""Pure numerical features; no webcam or persistence access belongs here."""

from signml.features.normalise import normalise_landmarks

__all__ = ["normalise_landmarks"]
