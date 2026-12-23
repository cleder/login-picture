"""The angle of a head, from stand-in landmarks."""

import numpy as np
import pytest

from login_picture import pose

__all__ = [
    "BOX",
    "FRAME",
    "see",
    "test_a_tilted_head_still_faces_the_camera",
    "test_angle",
]

FRAME = np.zeros((48, 64, 3), np.uint8)
BOX = (0, 40, 40, 0)


@pytest.fixture
def see(monkeypatch):
    """Set the landmarks: eyes 100 apart, the nose tip relative to their middle."""

    def landmarks(turn, nod, tilt=0.0):
        cos, sin = np.cos(tilt), np.sin(tilt)
        rotate = np.array([[cos, -sin], [sin, cos]])

        def point(x, y):
            return tuple(rotate @ (x, y))

        marks = {
            "left_eye": [point(-50, 0)],
            "right_eye": [point(50, 0)],
            "nose_bridge": [point(turn * 100, nod * 100)],
        }
        monkeypatch.setattr(
            "face_recognition.face_landmarks", lambda rgb, boxes, model: [marks]
        )

    return landmarks


@pytest.mark.parametrize(
    ("turn", "nod", "facing"),
    [(0.02, 0.47, True), (0.12, 0.47, True), (0.2, 0.47, False), (0.02, 0.3, False)],
    ids=["straight", "slightly turned", "turned", "looking up"],
)
def test_angle(see, turn, nod, facing):
    see(turn, nod)
    expected = np.hypot(turn - 0.02, nod - 0.47)
    assert pose.face_angle(FRAME, BOX) == pytest.approx(expected)
    assert pose.is_facing(FRAME, BOX) is facing


def test_a_tilted_head_still_faces_the_camera(see):
    see(0.02, 0.47, tilt=0.5)
    assert pose.face_angle(FRAME, BOX) == pytest.approx(0)
