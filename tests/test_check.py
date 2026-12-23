"""Matching and enrolment rules, with stand-in face detection."""

import numpy as np
import pytest

from login_picture import check

__all__ = [
    "FRAME",
    "KNOWN",
    "OWNER",
    "STRANGER",
    "near_owner",
    "see",
    "test_detection_size",
    "test_encode_detects_on_the_full_picture",
    "test_enrolment_accepts_exactly_one_face",
    "test_no_match_without_the_owner",
    "test_only_the_closest_face_is_returned",
    "test_owner_matches_whatever_the_order",
    "test_the_angle_is_that_of_the_matched_face",
    "test_tolerance",
]

FRAME = np.zeros((48, 64, 3), np.uint8)
OWNER = np.zeros(128)
STRANGER = np.ones(128)
KNOWN = (OWNER,)


def near_owner(distance):
    face = OWNER.copy()
    face[0] = distance
    return face


@pytest.fixture
def see(monkeypatch):
    """Set the faces that are found in the frame."""

    def faces(*encodings):
        monkeypatch.setattr(
            check.face_recognition,
            "face_locations",
            lambda rgb, model: [(number, 0, 0, 0) for number in range(len(encodings))],
        )
        # the angle of a face is the number of its place in the frame
        monkeypatch.setattr(check, "face_angle", lambda rgb, box: float(box[0]))
        monkeypatch.setattr(
            check.face_recognition,
            "face_encodings",
            lambda rgb, boxes, model: list(encodings),
        )

    return faces


@pytest.mark.parametrize("order", [1, -1], ids=["owner first", "owner last"])
def test_owner_matches_whatever_the_order(see, order):
    see(*[OWNER, STRANGER][::order])
    result = check.check_owner(KNOWN, FRAME)
    assert result.matched
    assert result.encoding is OWNER


def test_only_the_closest_face_is_returned(see):
    closest = near_owner(0.1)
    see(near_owner(0.3), closest)
    assert check.check_owner(KNOWN, FRAME).encoding is closest


def test_the_angle_is_that_of_the_matched_face(see):
    see(STRANGER, OWNER)
    assert check.check_owner(KNOWN, FRAME).angle == 1


@pytest.mark.parametrize(("distance", "matched"), [(0.39, True), (0.41, False)])
def test_tolerance(see, distance, matched):
    see(near_owner(distance))
    assert check.check_owner(KNOWN, FRAME).matched is matched


@pytest.mark.parametrize("faces", [(), (STRANGER,)], ids=["nobody", "stranger"])
def test_no_match_without_the_owner(see, faces):
    see(*faces)
    assert check.check_owner(KNOWN, FRAME) == check.CheckResult(matched=False)


@pytest.mark.parametrize(("faces", "matched"), [(0, False), (1, True), (2, False)])
def test_enrolment_accepts_exactly_one_face(see, faces, matched):
    see(*[STRANGER] * faces)
    assert check.check_enrolment(FRAME).matched is matched


@pytest.mark.parametrize(
    ("shape", "searched"),
    [((720, 1280), (180, 320)), ((480, 640), (180, 240)), ((120, 160), (120, 160))],
    ids=["720p is quartered", "480p is shrunk less", "small is left alone"],
)
def test_detection_size(monkeypatch, shape, searched):
    seen = {}

    def locate(rgb, model):
        seen["searched"] = rgb.shape[:2]
        height, width = rgb.shape[:2]
        return [(0, width, height, 0)]

    def encode(rgb, boxes, model):
        seen["encoded"] = rgb.shape[:2]
        seen["boxes"] = boxes
        return [OWNER]

    monkeypatch.setattr(check.face_recognition, "face_locations", locate)
    monkeypatch.setattr(check.face_recognition, "face_encodings", encode)
    check.check_enrolment(np.zeros((*shape, 3), np.uint8))
    height, width = shape
    assert seen == {
        "searched": searched,
        "encoded": shape,
        "boxes": [(0, width, height, 0)],
    }


def test_encode_detects_on_the_full_picture(monkeypatch):
    searched = []

    def locate(rgb, model):
        searched.append(rgb.shape[:2])
        return []

    monkeypatch.setattr(check.face_recognition, "face_locations", locate)
    monkeypatch.setattr(
        check.face_recognition, "face_encodings", lambda rgb, boxes, model: []
    )
    check.encode_faces(np.zeros((720, 1280, 3), np.uint8))
    assert searched == [(720, 1280)]
