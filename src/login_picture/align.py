"""Normalize captures, so that the face is in the same place in every picture."""

import pathlib
from collections.abc import Callable

import cv2
import dlib
import face_recognition_models
from numpy import ndarray

from login_picture.check import DETECTION_METHOD
from login_picture.gallery import Gallery, default_path
from login_picture.vendor.ffhq_alignment import image_align

__all__ = ["align", "align_captures", "default_output"]


def default_output() -> pathlib.Path:
    """Next to the gallery, so that aligned pictures are not taken for captures."""
    return default_path().with_name("login-capture-aligned")


def align(output: pathlib.Path | None = None) -> None:
    """Write an aligned copy of every capture that does not have one yet."""
    gallery = Gallery(default_path(), DETECTION_METHOD)
    align_captures(gallery.captures(), output or default_output(), _find_landmarks())


def align_captures(
    captures: list[pathlib.Path],
    output: pathlib.Path,
    find_landmarks: Callable[[pathlib.Path], list[list[tuple[int, int]]]],
) -> None:
    """Align each face of each capture into ``<capture>-<face>.jpg``."""
    output.mkdir(parents=True, exist_ok=True)
    for capture in captures:
        if not (output / f"{capture.stem}-0.jpg").exists():
            _align_faces(capture, output, find_landmarks)


def _align_faces(
    capture: pathlib.Path,
    output: pathlib.Path,
    find_landmarks: Callable[[pathlib.Path], list[list[tuple[int, int]]]],
) -> None:
    try:
        faces = find_landmarks(capture)
        # the first face is written last: its presence marks the capture as done
        for number, landmarks in reversed(list(enumerate(faces))):
            target = output / f"{capture.stem}-{number}.jpg"
            _write(target, image_align(str(capture), landmarks))
    except Exception as error:  # noqa: BLE001  one bad picture must not stop the rest
        print(f"{capture}: {error}")
        return
    print(f"{capture}: {len(faces)} face(s)")


def _write(target: pathlib.Path, picture: ndarray) -> None:
    """Write the picture completely or not at all."""
    partial_file = target.with_name(f"{target.stem}.partial.jpg")
    if not cv2.imwrite(str(partial_file), picture):
        msg = f"could not write {target}"
        raise OSError(msg)
    partial_file.replace(target)


def _find_landmarks() -> Callable[[pathlib.Path], list[list[tuple[int, int]]]]:
    """Return a function that finds the 68 landmarks of every face in a picture."""
    detector = dlib.get_frontal_face_detector()  # type: ignore
    predictor = dlib.shape_predictor(  # type: ignore
        face_recognition_models.pose_predictor_model_location()
    )

    def find(path: pathlib.Path) -> list[list[tuple[int, int]]]:
        picture = dlib.load_rgb_image(str(path))  # type: ignore
        return [
            [(point.x, point.y) for point in predictor(picture, face).parts()]
            for face in detector(picture, 1)
        ]

    return find
