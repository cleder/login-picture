"""Storing and reading captures and encodings, in a temporary directory."""

import pickle

import numpy as np
import pytest

from login_picture.gallery import Gallery, Outcome

__all__ = [
    "ENCODING",
    "FRAME",
    "encode_as",
    "encodings_in",
    "gallery",
    "run_encode",
    "test_a_capture_without_a_single_face_is_tried_once",
    "test_added_capture_is_known",
    "test_capture_without_an_encoding",
    "test_damaged_encoding_is_skipped_then_rebuilt",
    "test_encode_carries_on_past_an_unreadable_picture",
    "test_encoding_without_a_capture_is_ignored_and_kept",
    "test_missing_directory_is_an_empty_gallery",
    "test_no_encoding_when_the_picture_cannot_be_saved",
]

FRAME = np.zeros((48, 64, 3), np.uint8)
ENCODING = np.ones(128)


@pytest.fixture
def gallery(tmp_path):
    return Gallery(tmp_path, "cnn")


def encodings_in(path):
    return list(path.glob("*.cnn-encoded.pickle"))


def encode_as(*encodings):
    return lambda picture: list(encodings)


def run_encode(gallery, encode_faces):
    return [outcome for _, outcome in gallery.encode_missing(encode_faces)]


def test_added_capture_is_known(gallery, tmp_path):
    gallery.add(FRAME, ENCODING)
    assert gallery.capture_count() == 1
    assert len(gallery.known_encodings()) == 1
    assert not list(tmp_path.glob("*.tmp"))


def test_capture_without_an_encoding(gallery):
    gallery.add(FRAME, None)
    assert gallery.capture_count() == 1
    assert gallery.known_encodings() == ()


def test_no_encoding_when_the_picture_cannot_be_saved(gallery, tmp_path, monkeypatch):
    monkeypatch.setattr("login_picture.gallery.cv2.imwrite", lambda *args: False)
    gallery.add(FRAME, ENCODING)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "content",
    [
        b"",
        pickle.dumps(ENCODING)[:40],
        b"garbage",
        pickle.dumps("not an encoding"),
        pickle.dumps(np.full(128, np.nan)),
        pickle.dumps(np.full(128, np.inf)),
        pickle.dumps(np.full(128, "x")),
    ],
    ids=["empty", "truncated", "garbage", "wrong type", "nan", "infinite", "text"],
)
def test_damaged_encoding_is_skipped_then_rebuilt(gallery, tmp_path, content):
    gallery.add(FRAME, ENCODING)
    gallery.add(FRAME, ENCODING)
    encodings_in(tmp_path)[0].write_bytes(content)
    assert len(gallery.known_encodings()) == 1
    assert run_encode(gallery, encode_as(ENCODING)) == [Outcome.ENCODED]
    assert len(gallery.known_encodings()) == 2


def test_encoding_without_a_capture_is_ignored_and_kept(gallery, tmp_path):
    gallery.add(FRAME, ENCODING)
    next(tmp_path.glob("*.jpg")).unlink()
    assert gallery.known_encodings() == ()
    assert len(encodings_in(tmp_path)) == 1


def test_a_capture_without_a_single_face_is_tried_once(gallery):
    gallery.add(FRAME, None)
    assert run_encode(gallery, encode_as()) == [Outcome.NO_SINGLE_FACE]
    assert run_encode(gallery, pytest.fail) == []


def test_encode_carries_on_past_an_unreadable_picture(gallery, tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"not a picture")
    gallery.add(FRAME, None)
    outcomes = run_encode(gallery, encode_as(ENCODING))
    assert outcomes == [Outcome.UNREADABLE, Outcome.ENCODED]


def test_missing_directory_is_an_empty_gallery(tmp_path):
    gallery = Gallery(tmp_path / "missing", "cnn")
    assert gallery.capture_count() == 0
    assert gallery.known_encodings() == ()
