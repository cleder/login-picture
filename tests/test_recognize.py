"""The camera loop around a recognition session."""

import numpy as np
import pytest

from login_picture import recognize
from login_picture.session import RecognitionSession

__all__ = [
    "FakeCamera",
    "keys",
    "test_exits_when_the_camera_cannot_be_opened",
    "test_exits_when_the_camera_stops_delivering",
    "test_exits_without_encodings",
    "test_quit_keys_close_the_window",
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
        save=lambda frame, encodings: pytest.fail("nothing to save"),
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


def test_exits_without_encodings(monkeypatch):
    monkeypatch.setattr(recognize, "load_encodings", lambda path: ())
    with pytest.raises(SystemExit, match="No encodings"):
        recognize.recognize()


def test_exits_when_the_camera_cannot_be_opened(monkeypatch):
    monkeypatch.setattr(recognize, "load_encodings", lambda path: ("known",))
    monkeypatch.setattr(
        recognize, "get_camera_capture", lambda camera: (FakeCamera(opened=False), 1)
    )
    with pytest.raises(SystemExit, match="could not be opened"):
        recognize.recognize(camera=7)
