"""The angle of a head, from stand-in landmarks."""

import numpy as np
import pytest

from login_picture import pose

__all__ = [
    "BOX",
    "FRAME",
    "Rectangle",
    "see",
    "test_a_larger_neighbour_is_not_measured",
    "test_a_tilted_head_still_faces_the_camera",
    "test_angle",
    "test_the_box_is_kept_if_only_a_neighbour_is_found",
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


class Rectangle:
    def __init__(self, left, top, right, bottom):
        self.edges = left, top, right, bottom

    def left(self):
        return self.edges[0]

    def top(self):
        return self.edges[1]

    def right(self):
        return self.edges[2]

    def bottom(self):
        return self.edges[3]


def test_a_larger_neighbour_is_not_measured(monkeypatch):
    """Positions are in the surroundings, which are scaled up by 200 / 160."""
    own = Rectangle(40, 40, 140, 140)
    neighbour = Rectangle(140, 0, 200, 200)
    monkeypatch.setattr(pose, "_detector", lambda picture, upsample: [neighbour, own])
    frame = np.zeros((300, 300, 3), np.uint8)
    box = (100, 200, 200, 100)
    assert pose._reframe(frame, box) == (102, 182, 182, 102)


def test_the_box_is_kept_if_only_a_neighbour_is_found(monkeypatch):
    neighbour = Rectangle(190, 0, 200, 20)
    monkeypatch.setattr(pose, "_detector", lambda picture, upsample: [neighbour])
    frame = np.zeros((300, 300, 3), np.uint8)
    box = (100, 200, 200, 100)
    assert pose._reframe(frame, box) == box
