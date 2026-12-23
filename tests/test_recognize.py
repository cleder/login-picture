"""Choosing a check, and wiring camera, gallery and session together."""

import multiprocessing

import numpy as np
import pytest

from login_picture import recognize
from login_picture.check import CheckResult

__all__ = [
    "FRAME",
    "FakeCamera",
    "always_match",
    "test_enrols_a_new_gallery",
    "test_exits_when_encodings_are_missing",
    "test_exits_when_the_live_model_cannot_be_loaded",
    "test_never_enrols_when_there_are_already_many_captures",
    "test_recognizes_from_twenty_encodings",
    "test_saves_matches_and_releases_camera_and_workers",
]

FRAME = np.zeros((48, 64, 3), np.uint8)


class FakeCamera:
    """Shows a face until the test is over."""

    def __init__(self, index):
        self.released = False
        cameras.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.released = True

    def faces(self, facing=None):
        self.facing = facing
        while True:
            yield FRAME


cameras: list[FakeCamera] = []


def always_match(frame):
    return CheckResult(matched=True, encoding=np.zeros(128))


@pytest.mark.parametrize(("known", "captures"), [(0, 0), (19, 19), (0, 19)])
def test_enrols_a_new_gallery(known, captures):
    data = (np.zeros(128),) * known
    assert recognize.choose_check(data, captures) is recognize.check_enrolment


@pytest.mark.parametrize("captures", [20, 3000])
def test_recognizes_from_twenty_encodings(captures):
    check = recognize.choose_check((np.zeros(128),) * 20, captures)
    assert check not in (None, recognize.check_enrolment)


def test_never_enrols_when_there_are_already_many_captures():
    assert recognize.choose_check((np.zeros(128),) * 19, 20) is None


def test_exits_when_encodings_are_missing(monkeypatch, tmp_path):
    for number in range(20):
        (tmp_path / f"{number}.jpg").touch()
    monkeypatch.setattr(recognize, "default_path", lambda: tmp_path)
    with pytest.raises(SystemExit, match="encode"):
        recognize.recognize()


def test_exits_when_the_live_model_cannot_be_loaded(monkeypatch, tmp_path):
    cameras.clear()
    model = tmp_path / "damaged.onnx"
    model.write_bytes(b"not a model")
    monkeypatch.setattr("login_picture.check.LIVE_MODEL", model)
    monkeypatch.setattr(recognize, "default_path", lambda: tmp_path)
    monkeypatch.setattr(recognize, "Camera", FakeCamera)
    with pytest.raises(SystemExit, match="face detection model"):
        recognize.recognize()
    assert cameras == []


def test_saves_matches_and_releases_camera_and_workers(monkeypatch, tmp_path):
    cameras.clear()
    monkeypatch.setattr(recognize, "default_path", lambda: tmp_path)
    monkeypatch.setattr(recognize, "Camera", FakeCamera)
    monkeypatch.setattr(recognize, "choose_check", lambda *args: always_match)
    monkeypatch.setattr("login_picture.session.MAX_CAPTURES", 1)
    recognize.recognize()
    assert len(list(tmp_path.glob("*.jpg"))) == 1
    assert cameras[0].released
    assert cameras[0].facing is recognize.is_facing
    assert multiprocessing.active_children() == []
