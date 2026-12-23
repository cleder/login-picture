"""The camera module, with a stand-in device and screen."""

from itertools import islice

import numpy as np
import pytest

from login_picture import camera

__all__ = [
    "FakeDevice",
    "cameras",
    "open_camera",
    "plug_in",
    "screen",
    "test_a_failing_judge_does_not_end_the_preview",
    "test_a_requested_greyscale_camera_is_used",
    "test_exits_when_frames_stop",
    "test_exits_when_no_camera_responds",
    "test_falls_back_when_the_camera_does_not_respond",
    "test_judges_the_face_where_it_is_in_the_unmirrored_frame",
    "test_never_falls_back_to_a_greyscale_camera",
    "test_prefers_the_nearest_higher_number",
    "test_quit_keys_end_the_preview",
    "test_releases_the_device",
    "test_yields_frames_with_any_face_after_warm_up",
    "ticks",
]


class FakeDevice:
    def __init__(self, opened=True, frames=None, colour=False):
        self.opened, self.frames, self.colour = opened, frames, colour
        self.released = False

    def isOpened(self):
        return self.opened

    def set(self, prop, value):
        pass

    def get(self, prop):
        return 480

    def read(self):
        if self.frames == 0:
            return False, None
        if self.frames:
            self.frames -= 1
        frame = np.zeros((48, 64, 3), np.uint8)
        if self.colour:
            frame[:, :, 2] = 200
        return True, frame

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


@pytest.fixture
def cameras(monkeypatch, screen):
    """Connect several devices by number; all other numbers are absent."""

    def connect(**devices):
        monkeypatch.setattr(camera, "CAMERA_TIMEOUT", 0.2)
        absent = FakeDevice(opened=False)
        monkeypatch.setattr(
            camera.cv2,
            "VideoCapture",
            lambda index: devices.get(f"number_{index}", absent),
        )

    return connect


def open_camera(index, caplog):
    with camera.Camera(index):
        return caplog.messages


@pytest.mark.parametrize("state", [{"opened": False}, {"frames": 0}])
def test_falls_back_when_the_camera_does_not_respond(cameras, caplog, state):
    silent, other = FakeDevice(**state), FakeDevice(colour=True)
    cameras(number_4=silent, number_0=other)
    assert open_camera(4, caplog) == ["Camera 4 is not responding, using camera 0"]
    assert silent.released


def test_prefers_the_nearest_higher_number(cameras, caplog):
    cameras(number_3=FakeDevice(colour=True), number_5=FakeDevice(colour=True))
    assert open_camera(4, caplog) == ["Camera 4 is not responding, using camera 5"]


def test_never_falls_back_to_a_greyscale_camera(cameras, caplog):
    infrared = FakeDevice()
    cameras(number_3=infrared, number_0=FakeDevice(colour=True))
    assert open_camera(4, caplog) == ["Camera 4 is not responding, using camera 0"]
    assert infrared.released


def test_a_requested_greyscale_camera_is_used(cameras, caplog):
    cameras(number_2=FakeDevice(), number_0=FakeDevice(colour=True))
    assert open_camera(2, caplog) == []


def test_exits_when_no_camera_responds(cameras):
    cameras(number_0=FakeDevice(frames=0))
    with pytest.raises(SystemExit, match="no other camera"):
        camera.Camera(7)


def test_exits_when_frames_stop(plug_in, monkeypatch):
    device = plug_in(frames=1)
    monkeypatch.setattr(camera, "CAMERA_TIMEOUT", 0.2)
    with pytest.raises(SystemExit, match="stopped delivering"):
        ticks(100)
    assert device.released


@pytest.mark.parametrize("facing", [True, False])
def test_judges_the_face_where_it_is_in_the_unmirrored_frame(plug_in, facing):
    plug_in(faces=1)
    boxes = []

    def judge(frame, box):
        boxes.append((frame.shape[1], box))
        return facing

    with camera.Camera() as cam:
        list(islice(cam.faces(judge), camera.WARM_UP_FRAMES + 1))
    width, (top, right, bottom, left) = boxes[-1]
    assert (right, left) == (width - 1, width - 11)
    assert (top, bottom) == (20, 30)


def test_a_failing_judge_does_not_end_the_preview(plug_in, caplog):
    plug_in(faces=1)

    def judge(frame, box):
        raise RuntimeError("dlib")

    with camera.Camera() as cam:
        ticks_seen = list(islice(cam.faces(judge), camera.WARM_UP_FRAMES + 3))
    assert ticks_seen[-1] is not None
    assert caplog.text.count("Cannot tell") == 1
