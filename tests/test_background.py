"""Changing the background of a picture."""

import cv2
import numpy as np
import pytest

from login_picture import background
from login_picture.background import Background, background_changer

__all__ = [
    "LeftHalfIsAPerson",
    "picture",
    "stand_in",
    "test_blur_smooths_only_the_background",
    "test_keep_changes_nothing",
    "test_remove_blackens_only_the_background",
    "test_the_model_sees_no_person_in_stripes",
]


class LeftHalfIsAPerson:
    """Stand-in for the segmentation network."""

    def setInput(self, blob):
        assert blob.shape == (1, 3, 192, 192)

    def forward(self):
        maps = np.zeros((1, 2, 192, 192), np.float32)
        maps[0, 1, :, :96] = 1
        return maps


@pytest.fixture
def picture():
    """Vertical stripes, so that blurring is visible."""
    stripes = np.zeros((384, 384, 3), np.uint8)
    stripes[:, ::8] = 255
    return stripes


@pytest.fixture
def stand_in(monkeypatch):
    monkeypatch.setattr("cv2.dnn.readNet", lambda path: LeftHalfIsAPerson())


def test_keep_changes_nothing(picture):
    original = picture.copy()
    changed = background_changer(Background.KEEP)(picture)
    np.testing.assert_array_equal(changed, original)


@pytest.mark.usefixtures("stand_in")
def test_remove_blackens_only_the_background(picture):
    changed = background_changer(Background.REMOVE)(picture)
    np.testing.assert_array_equal(changed[:, :180], picture[:, :180])
    assert not changed[:, 204:].any()


@pytest.mark.usefixtures("stand_in")
def test_blur_smooths_only_the_background(picture):
    changed = background_changer(Background.BLUR)(picture)
    np.testing.assert_array_equal(changed[:, :180], picture[:, :180])
    blurred = cv2.GaussianBlur(picture, (0, 0), background.BLUR_SIGMA)
    np.testing.assert_array_equal(changed[:, 204:], blurred[:, 204:])
    assert changed[:, 250:350].mean() > 0
    assert changed[:, 250:350].std() < picture[:, 250:350].std() / 4


def test_the_model_sees_no_person_in_stripes(picture):
    changed = background_changer(Background.REMOVE)(picture)
    assert changed.shape == picture.shape
    assert changed.mean() < picture.mean() / 2
