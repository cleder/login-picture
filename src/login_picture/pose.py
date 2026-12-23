"""How far a head is turned away from the camera."""

import cv2
import dlib
import face_recognition
import numpy as np
from numpy import ndarray

__all__ = [
    "MAX_ANGLE",
    "SEARCH_MARGIN",
    "SEARCH_WIDTH",
    "STRAIGHT_NOD",
    "STRAIGHT_TURN",
    "Box",
    "face_angle",
    "is_facing",
]

# (top, right, bottom, left), as face_recognition describes a face
Box = tuple[int, int, int, int]

# up to this angle a face counts as facing the camera
MAX_ANGLE = 0.12
# where the nose tip is when facing the camera, seen from the middle of the
# eyes, in eye distances; typical values of the owner's captures
STRAIGHT_TURN = 0.02
STRAIGHT_NOD = 0.47
# the face is looked for again in its surroundings, scaled to this width
SEARCH_MARGIN = 0.3
SEARCH_WIDTH = 200
_detector = dlib.get_frontal_face_detector()  # type: ignore


def face_angle(rgb: ndarray, box: Box) -> float:
    """
    Return how far the nose tip is from where it is when facing the camera.

    Zero is straight on. The unit is the distance between the eyes. Tilting the
    head to a shoulder does not count, because aligning a capture undoes it.
    """
    marks = face_recognition.face_landmarks(rgb, [_reframe(rgb, box)], model="large")
    marks = marks[0]
    left = np.mean(marks["left_eye"], axis=0)
    right = np.mean(marks["right_eye"], axis=0)
    distance = float(np.linalg.norm(right - left))
    if not distance:
        return float("inf")
    across = (right - left) / distance
    down = np.array([-across[1], across[0]])
    nose = (np.asarray(marks["nose_bridge"][-1]) - (left + right) / 2) / distance
    return float(np.hypot(nose @ across - STRAIGHT_TURN, nose @ down - STRAIGHT_NOD))


def _reframe(rgb: ndarray, box: Box) -> Box:
    """
    Find the face in the box again, always with the same detector.

    Of the faces found around the box, the one that covers most of it is taken,
    so that a neighbour is never measured instead.

    The preview, the check and align use different detectors, and the angle
    depends on how the face is framed. The box is kept if nothing is found.
    """
    top, right, bottom, left = box
    margin = int(SEARCH_MARGIN * (right - left))
    y, x = max(top - margin, 0), max(left - margin, 0)
    around = rgb[y : bottom + margin, x : right + margin]
    scale = SEARCH_WIDTH / around.shape[1]
    size = (SEARCH_WIDTH, round(around.shape[0] * scale))
    found = _detector(cv2.resize(around, size), 0)
    candidates = [
        (
            y + int(face.top() / scale),
            x + int(face.right() / scale),
            y + int(face.bottom() / scale),
            x + int(face.left() / scale),
        )
        for face in found
    ]
    best = max(candidates, key=lambda other: _overlap(box, other), default=box)
    return best if _overlap(box, best) else box


def _overlap(one: Box, other: Box) -> int:
    """Area that two boxes have in common."""
    height = min(one[2], other[2]) - max(one[0], other[0])
    width = min(one[1], other[1]) - max(one[3], other[3])
    return max(height, 0) * max(width, 0)


def is_facing(frame: ndarray, box: Box) -> bool:
    """Whether the face in this part of a BGR frame looks at the camera."""
    return face_angle(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), box) <= MAX_ANGLE
