"""The camera module, with a stand-in device and screen."""

from itertools import islice

import numpy as np
import pytest

from login_picture import camera

__all__ = [
    "FakeDevice",
    "plug_in",
    "screen",
    "test_exits_when_frames_stop",
    "test_exits_when_it_cannot_be_opened",
    "test_quit_keys_end_the_preview",
    "test_releases_the_device",
    "test_yields_frames_with_any_face_after_warm_up",
    "ticks",
]


class FakeDevice:
    def __init__(self, opened=True, delivers=True):
        self.opened, self.delivers, self.released = opened, delivers, False

    def isOpened(self):
        return self.opened

    def set(self, prop, value):
        pass

    def get(self, prop):
        return 480

    def read(self):
        if not self.delivers:
            return False, None
        return True, np.zeros((48, 64, 3), np.uint8)

    def release(self):
        self.released = True


@pytest.fixture
def screen(monkeypatch):
    """Stand in for the screen; the returned list holds the keys to be pressed."""
    keys = []
    for name in ("namedWindow", "setWindowProperty", "imshow", "destroyAllWindows"):
        monkeypatch.setattr(camera.cv2, name, lambda *args: None)
    monkeypatch.setattr(
        camera.cv2, "waitKey", lambda delay: keys.pop(0) if keys else -1
    )
    return keys


@pytest.fixture
def plug_in(monkeypatch, screen):
    """Connect a stand-in device that sees the given number of faces."""

    def connect(faces=0, **state):
        device = FakeDevice(**state)
        boxes = np.array([(1, 20, 10, 10)] * faces)
        monkeypatch.setattr(camera.cv2, "VideoCapture", lambda index: device)
        monkeypatch.setattr(
            camera, "_get_face_detector", lambda size: lambda gray: boxes
        )
        return device

    return connect


def ticks(count):
    with camera.Camera() as cam:
        return list(islice(cam.faces(), count))


@pytest.mark.parametrize(("faces", "expected"), [(0, False), (1, True), (2, True)])
def test_yields_frames_with_any_face_after_warm_up(plug_in, faces, expected):
    plug_in(faces=faces)
    seen = ticks(camera.WARM_UP_FRAMES + 1)
    assert all(face is None for face in seen[:-1])
    assert (seen[-1] is not None) is expected


@pytest.mark.parametrize("key", [27, ord("q")])
def test_quit_keys_end_the_preview(plug_in, screen, key):
    plug_in()
    screen.extend([-1, key])
    assert len(ticks(100)) == 2


def test_releases_the_device(plug_in):
    device = plug_in()
    ticks(1)
    assert device.released


def test_exits_when_it_cannot_be_opened(plug_in):
    plug_in(opened=False)
    with pytest.raises(SystemExit, match="could not be opened"):
        camera.Camera(7)


def test_exits_when_frames_stop(plug_in, monkeypatch):
    device = plug_in(delivers=False)
    monkeypatch.setattr(camera, "CAMERA_TIMEOUT", 0.2)
    with pytest.raises(SystemExit, match="stopped delivering"):
        ticks(100)
    assert device.released
