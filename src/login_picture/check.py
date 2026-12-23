"""Decide whether a frame is a match, and which encoding to save with it."""

import functools
import pathlib
from typing import NamedTuple

import cv2
import face_recognition
from numpy import ndarray

from login_picture.pose import Box, face_angle

__all__ = [
    "DETECTION_METHOD",
    "LIVE_DETECTION_SIDE",
    "LIVE_MODEL",
    "LIVE_SCORE",
    "TOLERANCE",
    "CheckResult",
    "check_enrolment",
    "check_owner",
    "encode_faces",
    "load_live_detector",
    "locate_faces",
]

DETECTION_METHOD = "cnn"
# Largest distance between two encodings of the same face.
# Lower is more strict. 0.6 is typical best performance.
TOLERANCE = 0.4
# Live frames are searched with YuNet, from the OpenCV model zoo, MIT, see the
# licence next to it. The CNN takes seconds on a full frame.
LIVE_MODEL = (
    pathlib.Path(__file__).parent / "data" / "face_detection_yunet_2023mar.onnx"
)
# live frames are shrunk to this shorter side to find faces, half of 720p
LIVE_DETECTION_SIDE = 360
# how sure YuNet has to be that it found a face
LIVE_SCORE = 0.8


class CheckResult(NamedTuple):
    """Whether a frame matched, and the encoding and angle of the face that did."""

    matched: bool
    encoding: ndarray | None = None
    # how far that face looks away from the camera
    angle: float = 0.0


def locate_faces(rgb: ndarray) -> list[Box]:
    """Return each face in an RGB picture as ``(top, right, bottom, left)``."""
    return face_recognition.face_locations(rgb, model=DETECTION_METHOD)


def encode_faces(frame: ndarray) -> list[ndarray]:
    """Return one encoding for each face in the frame."""
    return _encode(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))[1]


def check_owner(known: tuple[ndarray, ...], frame: ndarray) -> CheckResult:
    """
    Look for the owner among all the faces in the frame.

    The result carries the encoding of the closest face, never anyone else's.
    """
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    faces = [
        (_distance(known, encoding), box, encoding)
        for box, encoding in zip(*_encode_live(rgb), strict=True)
    ]
    distance, box, encoding = min(
        faces, key=lambda item: item[0], default=(float("inf"), None, None)
    )
    if box is None or distance > TOLERANCE:
        return CheckResult(matched=False)
    return CheckResult(matched=True, encoding=encoding, angle=face_angle(rgb, box))


def check_enrolment(frame: ndarray) -> CheckResult:
    """Accept any face, as long as it is the only one in the frame."""
    encodings = _encode_live(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))[1]
    if len(encodings) != 1:
        return CheckResult(matched=False)
    return CheckResult(matched=True, encoding=encodings[0])


def _encode(rgb: ndarray) -> tuple[list[Box], list[ndarray]]:
    """Return where the faces are and their encodings."""
    boxes = locate_faces(rgb)
    return boxes, _describe(rgb, boxes)


def _encode_live(rgb: ndarray) -> tuple[list[Box], list[ndarray]]:
    """Like :func:`_encode`, but find the faces in a smaller copy of the frame."""
    boxes = _locate_in_smaller(rgb)
    return boxes, _describe(rgb, boxes)


def load_live_detector() -> cv2.FaceDetectorYN:
    """Load YuNet; raises ``cv2.error`` if its model is missing or damaged."""
    # the size is set for each frame
    return cv2.FaceDetectorYN.create(
        str(LIVE_MODEL), "", (0, 0), score_threshold=LIVE_SCORE
    )


@functools.cache
def _live_detector() -> cv2.FaceDetectorYN:
    """Load YuNet once in every process that checks frames."""
    return load_live_detector()


def _locate_in_smaller(rgb: ndarray) -> list[Box]:
    """Find faces in a shrunken copy and return them in the frame's coordinates."""
    height, width = rgb.shape[:2]
    scale = min(LIVE_DETECTION_SIDE / min(height, width), 1.0)
    small = cv2.resize(rgb, (round(width * scale), round(height * scale)))
    detector = _live_detector()
    detector.setInputSize((small.shape[1], small.shape[0]))
    faces = detector.detect(cv2.cvtColor(small, cv2.COLOR_RGB2BGR))[1]
    if faces is None:
        return []
    # each face is x, y, width, height, then landmarks and the score
    return [
        (
            max(round(y / scale), 0),
            min(round((x + w) / scale), width),
            min(round((y + h) / scale), height),
            max(round(x / scale), 0),
        )
        for x, y, w, h in (face[:4].tolist() for face in faces)
    ]


def _describe(rgb: ndarray, boxes: list[Box]) -> list[ndarray]:
    """Return the encoding of the face in each box."""
    return face_recognition.face_encodings(rgb, boxes, model="large")


def _distance(known: tuple[ndarray, ...], encoding: ndarray) -> float:
    """Distance to the nearest known encoding."""
    return float(min(face_recognition.face_distance(known, encoding), default="inf"))
