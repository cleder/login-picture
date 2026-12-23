"""Compute the face encodings for captures."""

from login_picture.gallery import Gallery, default_path
from login_picture.recognize import DETECTION_METHOD, encode_faces

__all__ = ["encode"]


def encode() -> None:
    """Write the missing encoding for every captured picture."""
    gallery = Gallery(default_path(), DETECTION_METHOD)
    for capture, outcome in gallery.encode_missing(encode_faces):
        print(f"{capture}: {outcome.value}")
