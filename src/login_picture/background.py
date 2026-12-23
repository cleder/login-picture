"""Keep, blur or remove everything behind the person in an aligned capture."""

import pathlib
from collections.abc import Callable
from enum import StrEnum
from typing import Any

import cv2
import numpy as np
from numpy import ndarray

__all__ = ["BLUR_SIGMA", "MODEL", "MODEL_SIZE", "Background", "background_changer"]

# PP-HumanSeg from the OpenCV model zoo, Apache 2.0, see the licence next to it
MODEL = pathlib.Path(__file__).parent / "data" / "human_segmentation_pphumanseg.onnx"
MODEL_SIZE = (192, 192)
BLUR_SIGMA = 18


class Background(StrEnum):
    """What to do with the background."""

    KEEP = "keep"
    BLUR = "blur"
    REMOVE = "remove"


def background_changer(background: Background) -> Callable[[ndarray], ndarray]:
    """Return a function that treats the background of a BGR picture."""
    if background is Background.KEEP:
        return lambda picture: picture
    # the OpenCV type stubs lack the dnn module
    network = cv2.dnn.readNet(str(MODEL))  # type: ignore

    def change(picture: ndarray) -> ndarray:
        person = _find_person(network, picture)[..., None]
        if background is Background.BLUR:
            behind = cv2.GaussianBlur(picture, (0, 0), BLUR_SIGMA)
        else:
            behind = np.zeros_like(picture)
        return (picture * person + behind * (1 - person)).round().astype(np.uint8)

    return change


def _find_person(network: Any, picture: ndarray) -> ndarray:
    """Return for every pixel how likely it shows a person, from 0 to 1."""
    blob = cv2.dnn.blobFromImage(  # type: ignore
        picture, 1 / 127.5, MODEL_SIZE, (127.5, 127.5, 127.5), swapRB=True
    )
    network.setInput(blob)
    # one batch with two maps: background and person
    likelihood = network.forward()[0][1].astype(np.float32)
    return cv2.resize(likelihood, (picture.shape[1], picture.shape[0]))
