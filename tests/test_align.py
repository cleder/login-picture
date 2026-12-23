"""Aligning captures, with stand-in landmarks."""

import cv2
import numpy as np
import pytest

from login_picture.align import (
    _claim_output,
    _face_cutter,
    align_captures,
    default_output,
)
from login_picture.background import Background
from login_picture.gallery import default_path

__all__ = [
    "FACE",
    "capture",
    "test_an_output_can_be_used_again_with_the_same_background",
    "test_carries_on_past_a_bad_picture",
    "test_each_angle_limit_has_its_own_output",
    "test_each_background_has_its_own_output",
    "test_falls_back_to_the_detector_of_the_checks",
    "test_leaves_out_angled_faces",
    "test_no_faces_in_a_blank_picture",
    "test_output_is_outside_the_gallery",
    "test_pictures_without_a_record_have_their_background",
    "test_refuses_to_mix_backgrounds_in_one_output",
    "test_skips_captures_that_are_already_aligned",
    "test_writes_one_aligned_picture_per_face",
]

FACE = np.zeros((1024, 1024, 3), np.uint8)


@pytest.fixture
def capture(tmp_path):
    path = tmp_path / "me.jpg"
    cv2.imwrite(str(path), np.zeros((240, 320, 3), np.uint8))
    return path


def test_writes_one_aligned_picture_per_face(capture, tmp_path):
    output = tmp_path / "aligned"
    align_captures([capture], output, lambda path: [FACE, FACE])
    assert sorted(p.name for p in output.iterdir()) == ["me-0.jpg", "me-1.jpg"]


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


@pytest.mark.parametrize("background", list(Background))
def test_output_is_outside_the_gallery(background):
    assert not default_output(background).is_relative_to(default_path())


def test_each_background_has_its_own_output():
    assert len({default_output(background) for background in Background}) == 3


def test_no_faces_in_a_blank_picture(capture):
    assert _face_cutter()(capture) == []


def test_falls_back_to_the_detector_of_the_checks(tmp_path, monkeypatch):
    """The fast detector finds nothing in noise, so the fallback places the face."""
    path = tmp_path / "noise.png"
    noise = np.random.default_rng(1).integers(0, 256, (240, 320, 3), np.uint8)
    cv2.imwrite(str(path), noise)
    cut = _face_cutter()
    chips = []
    for box in [(60, 220, 180, 100), (20, 120, 100, 40)]:
        monkeypatch.setattr("login_picture.align.locate_faces", lambda rgb, b=box: [b])
        (chip,) = cut(path)
        chips.append(chip)
    assert chips[0].shape == (1024, 1024, 3)
    assert not np.array_equal(chips[0], chips[1])


@pytest.mark.parametrize("background", list(Background))
def test_an_output_can_be_used_again_with_the_same_background(tmp_path, background):
    _claim_output(tmp_path / "out", background)
    _claim_output(tmp_path / "out", background)


def test_refuses_to_mix_backgrounds_in_one_output(tmp_path):
    _claim_output(tmp_path, Background.BLUR)
    with pytest.raises(SystemExit, match="--background blur"):
        _claim_output(tmp_path, Background.REMOVE)


def test_pictures_without_a_record_have_their_background(tmp_path):
    (tmp_path / "me-0.jpg").touch()
    with pytest.raises(SystemExit, match="--background keep"):
        _claim_output(tmp_path, Background.BLUR)
    _claim_output(tmp_path, Background.KEEP)


@pytest.mark.parametrize(("angle", "faces"), [(0.1, 1), (0.2, 0)])
def test_leaves_out_angled_faces(capture, monkeypatch, angle, faces):
    monkeypatch.setattr(
        "login_picture.align.locate_faces", lambda rgb: [(60, 220, 180, 100)]
    )
    monkeypatch.setattr("login_picture.align.face_angle", lambda rgb, box: angle)
    assert len(_face_cutter(max_angle=0.12)(capture)) == faces


def test_each_angle_limit_has_its_own_output(tmp_path):
    assert default_output(max_angle=0.12) != default_output()
    _claim_output(tmp_path, Background.KEEP, 0.12)
    _claim_output(tmp_path, Background.KEEP, 0.12)
    with pytest.raises(SystemExit, match="--max-angle 0.12"):
        _claim_output(tmp_path, Background.KEEP)
