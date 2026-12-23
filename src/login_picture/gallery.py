"""
The gallery: the owner's stored captures and their encodings.

Only this module knows where they live, how they are named and how they are read.
"""

import datetime
import getpass
import logging
import pathlib
import pickle
from collections.abc import Callable, Iterator
from enum import Enum

import cv2
import numpy as np
from numpy import ndarray

__all__ = ["ENCODING_SHAPE", "Gallery", "Outcome", "default_path"]

ENCODING_SHAPE = (128,)

logger = logging.getLogger(__name__)


class Outcome(Enum):
    """What happened to a capture that had no usable encoding."""

    ENCODED = "encoded"
    NO_SINGLE_FACE = "no single face found"
    UNREADABLE = "picture could not be opened"


def default_path() -> pathlib.Path:
    """Return ``~/Pictures/login-capture/``."""
    return pathlib.Path.home() / "Pictures" / "login-capture"


def _read_picture(path: pathlib.Path) -> ndarray | None:
    """Read a picture; OpenCV returns ``None`` for one it cannot open."""
    return cv2.imread(str(path))


def _is_encoding(value: object) -> bool:
    """Whether the value is 128 finite numbers."""
    return (
        isinstance(value, np.ndarray)
        and value.shape == ENCODING_SHAPE
        and value.dtype.kind == "f"
        and bool(np.isfinite(value).all())
    )


class Gallery:
    """Captures in one directory, each with at most one encoding."""

    def __init__(self, path: pathlib.Path, detection_method: str) -> None:
        self._path = path
        self._encoding_suffix = f".{detection_method}-encoded.pickle"
        # marks a capture that has been tried and cannot be encoded
        self._no_face_suffix = f".{detection_method}-noface"

    def capture_count(self) -> int:
        """Count the stored captures."""
        return len(self.captures())

    def known_encodings(self) -> tuple[ndarray, ...]:
        """Return the readable encodings of the captures that still exist."""
        loaded = (self._load(self._encoding_of(c)) for c in self.captures())
        return tuple(encoding for encoding in loaded if encoding is not None)

    def add(self, frame: ndarray, encoding: ndarray | None) -> None:
        """Store a capture, with the encoding of the matched face if there is one."""
        self._path.mkdir(parents=True, exist_ok=True)
        now = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S-%f")
        capture = self._path / f"{getpass.getuser()}-{now}.jpg"
        if not cv2.imwrite(str(capture), frame, [cv2.IMWRITE_JPEG_QUALITY, 100]):
            logger.error("Could not save %s", capture)
            return
        if encoding is not None:
            self._store(capture, encoding)

    def encode_missing(
        self, encode_faces: Callable[[ndarray], list[ndarray]]
    ) -> Iterator[tuple[pathlib.Path, Outcome]]:
        """
        Encode every capture that lacks a readable encoding.

        ``encode_faces`` returns one encoding for each face in a picture.
        Captures are handled as the result is consumed.
        """
        for capture in self.captures():
            if self._needs_encoding(capture):
                yield capture, self._encode(capture, encode_faces)

    def captures(self) -> list[pathlib.Path]:
        """Return the stored captures, oldest first."""
        return sorted(self._path.glob("*.jpg"))

    def _encoding_of(self, capture: pathlib.Path) -> pathlib.Path:
        return capture.with_name(capture.name + self._encoding_suffix)

    def _no_face_marker(self, capture: pathlib.Path) -> pathlib.Path:
        return capture.with_name(capture.name + self._no_face_suffix)

    def _needs_encoding(self, capture: pathlib.Path) -> bool:
        if self._no_face_marker(capture).exists():
            return False
        return self._load(self._encoding_of(capture)) is None

    def _encode(
        self,
        capture: pathlib.Path,
        encode_faces: Callable[[ndarray], list[ndarray]],
    ) -> Outcome:
        picture = _read_picture(capture)
        if picture is None:
            return Outcome.UNREADABLE
        encodings = encode_faces(picture)
        if len(encodings) != 1:
            self._encoding_of(capture).unlink(missing_ok=True)
            self._no_face_marker(capture).touch()
            return Outcome.NO_SINGLE_FACE
        self._store(capture, encodings[0])
        return Outcome.ENCODED

    def _store(self, capture: pathlib.Path, encoding: ndarray) -> None:
        """Write the encoding completely or not at all."""
        target = self._encoding_of(capture)
        partial_file = target.with_name(target.name + ".tmp")
        partial_file.write_bytes(pickle.dumps(encoding))
        partial_file.replace(target)

    def _load(self, path: pathlib.Path) -> ndarray | None:
        """Read an encoding, or return ``None`` if it is missing or damaged."""
        try:
            encoding = pickle.loads(path.read_bytes())
        except FileNotFoundError:
            return None
        except Exception as error:  # noqa: BLE001  damaged pickles raise many errors
            logger.warning("Skipping damaged encoding %s: %s", path, error)
            return None
        if not _is_encoding(encoding):
            logger.warning("Skipping damaged encoding %s: not an encoding", path)
            return None
        return encoding
