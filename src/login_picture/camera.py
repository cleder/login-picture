"""
The camera and its full screen preview.

Everything that touches the device or the screen lives here.
"""

import logging
import pathlib
import sys
import time
from collections.abc import Callable, Iterator
from functools import partial
from types import TracebackType
from typing import Self

import cv2
from numpy import ndarray

from login_picture.pose import Box

__all__ = [
    "CAMERA_NUMBERS",
    "CAMERA_TIMEOUT",
    "FACE_RATIO",
    "PROBE_FRAMES",
    "QUIT_KEYS",
    "WARM_UP_FRAMES",
    "WINDOW_NAME",
    "Camera",
]

WARM_UP_FRAMES = 10
CAMERA_TIMEOUT = 3.0
QUIT_KEYS = (27, ord("q"))  # Esc or q
WINDOW_NAME = "Recognize me"
# camera numbers that are tried when the requested one is not responding
CAMERA_NUMBERS = range(10)
PROBE_FRAMES = 10
logger = logging.getLogger(__name__)
# a face must be at least this fraction of the shorter side of the picture
FACE_RATIO = 3


class Camera:
    """
    An open camera, to be used as a context manager.

    Leaving the context releases the device and closes the preview.
    """

    def __init__(self, index: int = 0) -> None:
        """Open the camera, or another one if it is not responding."""
        self._video = _open_responding_camera(index)
        width = self._video.get(cv2.CAP_PROP_FRAME_WIDTH)
        height = self._video.get(cv2.CAP_PROP_FRAME_HEIGHT)
        self._min_face_size = int(min(width, height) / FACE_RATIO)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._video.release()
        cv2.destroyAllWindows()

    def faces(
        self, facing: Callable[[ndarray, Box], bool] | None = None
    ) -> Iterator[ndarray | None]:
        """
        Show the preview until the user quits.

        Yield once for every tick: a frame showing a face, or ``None``. With
        ``facing``, faces that look away are marked in the preview.
        """
        _create_window()
        facing = _guarded(facing) if facing else None
        detector = _get_face_detector(self._min_face_size)
        frame_count = 0
        last_frame_at = time.monotonic()
        while True:
            # the first frames are skipped to allow the camera to adjust
            delivered, face = self._show_next(
                detector, facing, frame_count < WARM_UP_FRAMES
            )
            if delivered:
                frame_count += 1
                last_frame_at = time.monotonic()
            elif time.monotonic() - last_frame_at >= CAMERA_TIMEOUT:
                sys.exit("The camera stopped delivering frames.")
            yield face
            if cv2.waitKey(30) & 0xFF in QUIT_KEYS:
                return

    def _show_next(
        self,
        detector: Callable[[ndarray], ndarray],
        facing: Callable[[ndarray, Box], bool] | None,
        warming_up: bool,
    ) -> tuple[bool, ndarray | None]:
        """Read and display a frame; return it if it is worth checking."""
        delivered, frame = self._video.read()
        if not delivered:
            time.sleep(0.1)
            return False, None
        frame.flags.writeable = False
        # flip the frame so that it is the mirror view
        flipped = cv2.flip(frame, 1)
        found = _mark_faces(frame, flipped, detector, facing, warming_up)
        cv2.imshow(WINDOW_NAME, flipped)
        return True, frame if found and not warming_up else None


def _open_responding_camera(index: int) -> cv2.VideoCapture:
    """
    Open the requested camera, falling back to the nearest one that responds.

    A fallback has to deliver colour, which rules out infrared sensors.
    """
    video = _open(index, needs_colour=False)
    if video is not None:
        return video
    # camera numbers shift when devices are reconnected, so look nearby first
    others = sorted(
        (number for number in CAMERA_NUMBERS if number != index),
        key=lambda number: (abs(number - index), number < index),
    )
    for number in others:
        video = _open(number, needs_colour=True)
        if video is not None:
            logger.warning(
                "Camera %d is not responding, using camera %d", index, number
            )
            return video
    sys.exit(f"Camera {index} is not responding and there is no other camera.")


def _open(index: int, needs_colour: bool) -> cv2.VideoCapture | None:
    """Open a camera and make sure that it delivers usable frames."""
    video = cv2.VideoCapture(index)
    if video.isOpened():
        # set the resolution to the maximum value
        video.set(cv2.CAP_PROP_FRAME_WIDTH, 10_000)
        video.set(cv2.CAP_PROP_FRAME_HEIGHT, 10_000)
        if _delivers(video, needs_colour):
            return video
    video.release()
    return None


def _delivers(video: cv2.VideoCapture, needs_colour: bool) -> bool:
    """Read a few frames, within the camera timeout, looking for a usable one."""
    deadline = time.monotonic() + CAMERA_TIMEOUT
    frames = 0
    while frames < PROBE_FRAMES and time.monotonic() < deadline:
        delivered, frame = video.read()
        if not delivered:
            time.sleep(0.1)
            continue
        if not needs_colour or _has_colour(frame):
            return True
        frames += 1
    return False


def _has_colour(frame: ndarray) -> bool:
    """Greyscale frames have identical blue, green and red channels."""
    blue, green, red = cv2.split(frame)
    return bool((blue != green).any() or (green != red).any())


def _create_window() -> None:
    """Create an output window and set it to full screen."""
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_TOPMOST, 1)


def _get_face_detector(min_size: int) -> Callable[[ndarray], ndarray]:
    """Create a face detection classifier and return a detection function."""
    datapath = (
        pathlib.Path(__file__).resolve().parent
        / "data"
        / "haarcascade_frontalface_default.xml"
    )
    haar_face_cascade = cv2.CascadeClassifier(str(datapath))
    return partial(
        haar_face_cascade.detectMultiScale,
        scaleFactor=1.1,
        minNeighbors=3,
        minSize=(min_size, min_size),
    )


def _guarded(
    facing: Callable[[ndarray, Box], bool],
) -> Callable[[ndarray, Box], bool]:
    """Stop judging after a failure: the preview must not end the session."""
    failed = False

    def judge(frame: ndarray, box: Box) -> bool:
        nonlocal failed
        if not failed:
            try:
                return facing(frame, box)
            except Exception:  # whatever dlib raises, the preview goes on
                logger.exception("Cannot tell whether a face looks at the camera")
                failed = True
        return True

    return judge


def _mark_faces(
    frame: ndarray,
    flipped: ndarray,
    detector: Callable[[ndarray], ndarray],
    facing: Callable[[ndarray, Box], bool] | None,
    warming_up: bool,
) -> bool:
    """Draw a box around each face and report whether there was one."""
    faces = detector(cv2.cvtColor(flipped, cv2.COLOR_BGR2GRAY))
    for x, y, w, h in faces:
        label = f"Face {w}x{h}"
        color = (0, 0, 255) if warming_up else (0, 255, 0)
        # the face is found in the mirror view, but judged in the frame itself
        right = frame.shape[1] - x
        if (
            facing
            and not warming_up
            and not facing(frame, (y, right, y + h, right - w))
        ):
            color = (0, 165, 255)  # orange
            label = "Look at the camera"
        cv2.rectangle(flipped, (x, y), (x + w, y + h), color, 3)
        size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)
        cv2.rectangle(
            flipped, (x, y - size[1]), (x + size[0], y), (255, 255, 255), cv2.FILLED
        )
        cv2.putText(flipped, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    return len(faces) > 0
