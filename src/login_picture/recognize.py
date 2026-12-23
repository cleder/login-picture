"""Recognize my face."""

import sys
from collections.abc import Callable
from functools import partial
from multiprocessing import cpu_count
from multiprocessing.pool import Pool

import cv2
from numpy import ndarray

from login_picture.camera import Camera
from login_picture.check import (
    DETECTION_METHOD,
    CheckResult,
    check_enrolment,
    check_owner,
    load_live_detector,
)
from login_picture.gallery import Gallery, default_path
from login_picture.pose import is_facing
from login_picture.session import RecognitionSession

__all__ = [
    "ENROLMENT_THRESHOLD",
    "choose_check",
    "get_max_workers",
    "recognize",
]

# below this many encodings, faces are enrolled instead of recognized
ENROLMENT_THRESHOLD = 20


def choose_check(
    known: tuple[ndarray, ...],
    capture_count: int,
) -> Callable[[ndarray], CheckResult] | None:
    """
    Choose between recognition and enrolment.

    Enrolment accepts any face, so it is only for a new gallery: ``None`` means
    there are plenty of captures but too few encodings to do either safely.
    """
    if len(known) >= ENROLMENT_THRESHOLD:
        return partial(check_owner, known)
    if capture_count < ENROLMENT_THRESHOLD:
        return check_enrolment
    return None


def get_max_workers() -> int:
    """
    Get the maximum number of workers for the ProcessPoolExecutor.

    Only use half of the reported CPUs x86_64 CPUs report 2 threads per core.
    The upper limit is 32 workers.
    """
    return min(max((cpu_count() // 2) - 1, 1), 32)


def recognize(camera: int = 0) -> None:
    """Save pictures of your face, enrolling it first if it is not yet known."""
    gallery = Gallery(default_path(), DETECTION_METHOD)
    check = choose_check(gallery.known_encodings(), gallery.capture_count())
    if check is None:
        sys.exit("Too few encodings. Run `login-picture encode` first.")
    # in a worker this would only fail every check, and nothing would be saved
    try:
        load_live_detector()
    except cv2.error as error:
        sys.exit(f"Cannot load the face detection model: {error}")
    with Camera(camera) as device, Pool(processes=get_max_workers()) as pool:
        session = RecognitionSession(
            start_check=lambda frame: pool.apply_async(check, (frame,)),
            save=gallery.add,
            max_checks=get_max_workers() + 1,
        )
        # enrolment takes any angle, so the preview does not ask for one
        facing = None if check is check_enrolment else is_facing
        try:
            for face in device.faces(facing):
                session.advance(face)
                if session.finished:
                    break
        finally:
            session.close()
