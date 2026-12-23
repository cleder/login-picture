"""Matching and enrolment rules, with stand-in face detection."""

import numpy as np
import pytest

from login_picture import check

__all__ = [
    "FRAME",
    "KNOWN",
    "OWNER",
    "STRANGER",
    "Detector",
    "near_owner",
    "see",
    "test_encode_detects_on_the_full_picture",
    "test_enrolment_accepts_exactly_one_face",
    "test_live_boxes_stay_inside_the_frame",
    "test_live_detection",
    "test_no_match_without_the_owner",
    "test_only_the_closest_face_is_returned",
    "test_owner_matches_whatever_the_order",
    "test_the_angle_is_that_of_the_matched_face",
    "test_the_bundled_model_finds_nothing_in_a_blank_frame",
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
        monkeypatch.setattr(
            check,
            "_locate_in_smaller",
            lambda rgb: [(number, 0, 0, 0) for number in range(len(encodings))],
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


class Detector:
    """Stands in for YuNet and finds the given faces in whatever it is shown."""

    def __init__(self, *faces):
        self.faces = np.array(faces, np.float32) if faces else None

    def setInputSize(self, size):
        self.size = size

    def detect(self, picture):
        height, width = picture.shape[:2]
        assert self.size == (width, height)
        self.searched = (height, width)
        return 1, self.faces


@pytest.mark.parametrize(
    ("shape", "searched", "box"),
    [
        ((720, 1280), (360, 640), (40, 80, 120, 20)),
        ((480, 640), (360, 480), (27, 53, 80, 13)),
        ((240, 320), (240, 320), (20, 40, 60, 10)),
    ],
    ids=["720p is halved", "480p is shrunk less", "small is left alone"],
)
def test_live_detection(monkeypatch, shape, searched, box):
    # x, y, width, height in the shrunken copy
    detector = Detector((10, 20, 30, 40))
    monkeypatch.setattr(check, "_live_detector", lambda: detector)
    seen = {}

    def encode(rgb, boxes, model):
        seen["encoded"] = rgb.shape[:2]
        seen["boxes"] = boxes
        return [OWNER]

    monkeypatch.setattr(check.face_recognition, "face_encodings", encode)
    assert check.check_enrolment(np.zeros((*shape, 3), np.uint8)).matched
    assert detector.searched == searched
    assert seen == {"encoded": shape, "boxes": [box]}


def test_live_boxes_stay_inside_the_frame(monkeypatch):
    detector = Detector((-5, -5, 700, 400))
    monkeypatch.setattr(check, "_live_detector", lambda: detector)
    rgb = np.zeros((720, 1280, 3), np.uint8)
    assert check._locate_in_smaller(rgb) == [(0, 1280, 720, 0)]


def test_the_bundled_model_finds_nothing_in_a_blank_frame():
    assert check._locate_in_smaller(np.zeros((720, 1280, 3), np.uint8)) == []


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
