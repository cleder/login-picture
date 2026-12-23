"""The camera loop around a recognition session."""

import numpy as np
import pytest

from login_picture import recognize
from login_picture.session import RecognitionSession

__all__ = [
    "FakeCamera",
    "keys",
    "test_enrols_a_new_gallery",
    "test_exits_when_encodings_are_missing",
    "test_exits_when_the_camera_cannot_be_opened",
    "test_exits_when_the_camera_stops_delivering",
    "test_frames_with_any_face_are_checked",
    "test_never_enrols_when_there_are_already_many_captures",
    "test_quit_keys_close_the_window",
    "test_recognizes_from_twenty_encodings",
    "watch",
]


class FakeCamera:
    def __init__(self, opened=True, delivers=True):
        self.opened, self.delivers, self.released = opened, delivers, False

    def isOpened(self):
        return self.opened

    def read(self):
        if not self.delivers:
            return False, None
        return True, np.zeros((48, 64, 3), np.uint8)

    def release(self):
        self.released = True


@pytest.fixture
def keys(monkeypatch):
    pressed = []
    monkeypatch.setattr(recognize.cv2, "imshow", lambda *args: None)
    monkeypatch.setattr(recognize.cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(
        recognize.cv2, "waitKey", lambda delay: pressed.pop(0) if pressed else -1
    )
    return pressed


def watch(camera):
    session = RecognitionSession(
        start_check=lambda frame: pytest.fail("no face, so no check"),
        save=lambda frame, encoding: pytest.fail("nothing to save"),
        max_checks=1,
    )
    recognize.watch_camera(camera, "window", lambda gray: np.empty((0, 4)), session)


@pytest.mark.parametrize("key", [27, ord("q")])
def test_quit_keys_close_the_window(keys, key):
    keys.extend([-1, key])
    watch(FakeCamera())
    assert keys == []


def test_exits_when_the_camera_stops_delivering(keys, monkeypatch):
    monkeypatch.setattr(recognize, "CAMERA_TIMEOUT", 0.2)
    with pytest.raises(SystemExit, match="stopped delivering"):
        watch(FakeCamera(delivers=False))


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


def test_exits_when_the_camera_cannot_be_opened(monkeypatch, tmp_path):
    monkeypatch.setattr(recognize, "default_path", lambda: tmp_path)
    monkeypatch.setattr(
        recognize, "get_camera_capture", lambda camera: (FakeCamera(opened=False), 1)
    )
    with pytest.raises(SystemExit, match="could not be opened"):
        recognize.recognize(camera=7)


@pytest.mark.parametrize(
    ("faces", "worth_checking"), [(0, False), (1, True), (2, True)]
)
def test_frames_with_any_face_are_checked(faces, worth_checking):
    boxes = [(1, 20, 10, 10)] * faces
    frame = np.zeros((48, 64, 3), np.uint8)
    detected, _ = recognize.detect_face(frame, lambda gray: np.array(boxes))
    assert detected is worth_checking
