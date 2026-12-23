"""Aligning captures, with stand-in landmarks."""

import cv2
import numpy as np
import pytest

from login_picture.align import align_captures, default_output
from login_picture.gallery import default_path

__all__ = [
    "FACE",
    "capture",
    "test_carries_on_past_a_bad_picture",
    "test_output_is_outside_the_gallery",
    "test_skips_captures_that_are_already_aligned",
    "test_writes_one_aligned_picture_per_face",
]

# 68 points of a face that is looking straight ahead
FACE = [(100, 100)] * 36 + [(80, 90)] * 6 + [(120, 90)] * 6
FACE += [(85, 130)] * 6 + [(115, 130)] * 14


@pytest.fixture
def capture(tmp_path):
    path = tmp_path / "me.jpg"
    cv2.imwrite(str(path), np.zeros((240, 320, 3), np.uint8))
    return path


def test_writes_one_aligned_picture_per_face(capture, tmp_path):
    output = tmp_path / "aligned"
    align_captures([capture], output, lambda path: [FACE, FACE])
    assert sorted(p.name for p in output.iterdir()) == ["me-0.jpg", "me-1.jpg"]
    assert cv2.imread(str(output / "me-0.jpg")).shape == (1024, 1024, 3)


def test_skips_captures_that_are_already_aligned(capture, tmp_path):
    (tmp_path / "me-0.jpg").touch()
    align_captures([capture], tmp_path, lambda path: pytest.fail("already aligned"))


def test_carries_on_past_a_bad_picture(capture, tmp_path, capsys):
    def find(path):
        if path.name == "broken.jpg":
            msg = "cannot read"
            raise RuntimeError(msg)
        return [FACE]

    align_captures([tmp_path / "broken.jpg", capture], tmp_path / "out", find)
    assert (tmp_path / "out" / "me-0.jpg").exists()
    assert "cannot read" in capsys.readouterr().out


def test_output_is_outside_the_gallery():
    assert not default_output().is_relative_to(default_path())
