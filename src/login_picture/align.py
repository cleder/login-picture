"""Normalize captures, so that the face is in the same place in every picture."""

import pathlib
import sys
from collections.abc import Callable
from typing import Any

import cv2
import dlib
import face_recognition_models
from numpy import ndarray

from login_picture.background import Background, background_changer
from login_picture.check import DETECTION_METHOD, locate_faces
from login_picture.gallery import Gallery, default_path
from login_picture.pose import face_angle

__all__ = ["PADDING", "SIZE", "align", "align_captures", "default_output"]

SIZE = 1024
# room around the face, as a fraction of its size on each side
PADDING = 0.5


def default_output(
    background: Background = Background.KEEP, max_angle: float | None = None
) -> pathlib.Path:
    """
    Next to the gallery, so that aligned pictures are not taken for captures.

    Each combination of options has its own directory, because pictures that
    already exist are not written again.
    """
    suffix = "" if background is Background.KEEP else f"-{background}"
    if max_angle is not None:
        suffix += f"-angle{max_angle}"
    return default_path().with_name(f"login-capture-aligned{suffix}")


def align(
    output: pathlib.Path | None = None,
    background: Background = Background.KEEP,
    max_angle: float | None = None,
) -> None:
    """
    Write an aligned copy of every capture that does not have one yet.

    ``max_angle`` leaves out faces that look further away from the camera.
    """
    target = output or default_output(background, max_angle)
    _claim_output(target, background, max_angle)
    gallery = Gallery(default_path(), DETECTION_METHOD)
    cut, change = _face_cutter(max_angle), background_changer(background)
    align_captures(
        gallery.captures(),
        target,
        lambda capture: [change(face) for face in cut(capture)],
    )


def _claim_output(
    output: pathlib.Path, background: Background, max_angle: float | None = None
) -> None:
    """
    Record the options of the pictures, and refuse to mix different ones.

    Pictures that exist are skipped, so a mix would leave the old ones in place.
    """
    options = str(background)
    if max_angle is not None:
        options += f" --max-angle {max_angle}"
    record = output / ".background"
    if record.exists():
        used = record.read_text().strip()
    else:
        # pictures without a record were written with the default options
        used = Background.KEEP if any(output.glob("*.jpg")) else options
    if used != options:
        sys.exit(f"{output} holds pictures made with --background {used}.")
    output.mkdir(parents=True, exist_ok=True)
    record.write_text(f"{options}\n")


def align_captures(
    captures: list[pathlib.Path],
    output: pathlib.Path,
    cut_faces: Callable[[pathlib.Path], list[ndarray]],
) -> None:
    """Write each face of each capture to ``<capture>-<face>.jpg``."""
    output.mkdir(parents=True, exist_ok=True)
    for capture in captures:
        if not (output / f"{capture.stem}-0.jpg").exists():
            _align_faces(capture, output, cut_faces)


def _align_faces(
    capture: pathlib.Path,
    output: pathlib.Path,
    cut_faces: Callable[[pathlib.Path], list[ndarray]],
) -> None:
    try:
        faces = cut_faces(capture)
        # the first face is written last: its presence marks the capture as done
        for number, face in reversed(list(enumerate(faces))):
            _write(output / f"{capture.stem}-{number}.jpg", face)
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


def _face_cutter(
    max_angle: float | None = None,
) -> Callable[[pathlib.Path], list[ndarray]]:
    """
    Return a function that cuts the upright, centred faces out of a picture.

    This is the alignment dlib applies before it computes an encoding.
    """
    detector = dlib.get_frontal_face_detector()  # type: ignore
    predictor = dlib.shape_predictor(  # type: ignore
        face_recognition_models.pose_predictor_model_location()
    )

    def find(picture: ndarray) -> list:
        """Use the fast detector, and the one of the checks if it finds nothing."""
        return list(detector(picture, 1)) or [
            dlib.rectangle(left, top, right, bottom)  # type: ignore
            for top, right, bottom, left in locate_faces(picture)
        ]

    def wanted(picture: ndarray, face: Any) -> bool:
        box = (face.top(), face.right(), face.bottom(), face.left())
        return max_angle is None or face_angle(picture, box) <= max_angle

    def cut(path: pathlib.Path) -> list[ndarray]:
        picture = dlib.load_rgb_image(str(path))  # type: ignore
        return [
            cv2.cvtColor(
                dlib.get_face_chip(  # type: ignore
                    picture, predictor(picture, face), size=SIZE, padding=PADDING
                ),
                cv2.COLOR_RGB2BGR,
            )
            for face in find(picture)
            if wanted(picture, face)
        ]

    return cut
