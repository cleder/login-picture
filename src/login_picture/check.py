"""Decide whether a frame is a match, and which encoding to save with it."""

from typing import NamedTuple

import cv2
import face_recognition
from numpy import ndarray

__all__ = [
    "DETECTION_METHOD",
    "TOLERANCE",
    "CheckResult",
    "check_enrolment",
    "check_owner",
    "encode_faces",
    "locate_faces",
]

DETECTION_METHOD = "cnn"
# Largest distance between two encodings of the same face.
# Lower is more strict. 0.6 is typical best performance.
TOLERANCE = 0.4


class CheckResult(NamedTuple):
    """Whether a frame matched, and the encoding of the face that did."""

    matched: bool
    encoding: ndarray | None = None


def locate_faces(rgb: ndarray) -> list[tuple[int, int, int, int]]:
    """Return each face in an RGB picture as ``(top, right, bottom, left)``."""
    return face_recognition.face_locations(rgb, model=DETECTION_METHOD)


def encode_faces(frame: ndarray) -> list[ndarray]:
    """Return one encoding for each face in the frame."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    boxes = locate_faces(rgb)
    return face_recognition.face_encodings(rgb, boxes, model="large")


def check_owner(known: tuple[ndarray, ...], frame: ndarray) -> CheckResult:
    """
    Look for the owner among all the faces in the frame.

    The result carries the encoding of the closest face, never anyone else's.
    """
    faces = [(_distance(known, face), face) for face in encode_faces(frame)]
    distance, encoding = min(
        faces, key=lambda item: item[0], default=(float("inf"), None)
    )
    if distance > TOLERANCE:
        return CheckResult(matched=False)
    return CheckResult(matched=True, encoding=encoding)


def check_enrolment(frame: ndarray) -> CheckResult:
    """Accept any face, as long as it is the only one in the frame."""
    encodings = encode_faces(frame)
    if len(encodings) != 1:
        return CheckResult(matched=False)
    return CheckResult(matched=True, encoding=encodings[0])


def _distance(known: tuple[ndarray, ...], encoding: ndarray) -> float:
    """Distance to the nearest known encoding."""
    return float(min(face_recognition.face_distance(known, encoding), default="inf"))
