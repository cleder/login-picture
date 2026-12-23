"""Rules of the recognition session, with immediate checks and a fake clock."""

from itertools import pairwise

import numpy as np
import pytest

from login_picture.check import CheckResult
from login_picture.session import RecognitionSession

__all__ = [
    "FRAME",
    "FakeCheck",
    "Harness",
    "test_a_check_that_never_finishes_does_not_block",
    "test_a_crashing_check_is_a_non_match",
    "test_captures_are_at_least_a_second_apart",
    "test_closes_five_seconds_after_first_match_without_a_face",
    "test_gives_up_after_thirty_seconds_and_saves_nothing",
    "test_late_non_match_does_not_keep_the_session_open",
    "test_limits_running_checks",
    "test_slow_checks_still_give_four_captures",
    "test_stops_at_four_captures",
]

FRAME = np.zeros((2, 2, 3), np.uint8)


class FakeCheck:
    def __init__(self, matches=1, done=True, error=None):
        self.matches, self.done, self.error = matches, done, error

    def ready(self):
        return self.done

    def get(self):
        if self.error:
            raise self.error
        return CheckResult(bool(self.matches), np.zeros(128))


class Harness:
    def __init__(self, *checks, default=None, max_checks=3):
        self.now = 0.0
        self.saved = []
        self.started = []
        self._checks = list(checks)
        self._default = default or {"matches": 0}
        self.session = RecognitionSession(
            start_check=self._start,
            save=lambda frame, encoding: self.saved.append(frame),
            max_checks=max_checks,
            clock=lambda: self.now,
        )

    def finished(self):
        return self.session.finished

    def _start(self, frame):
        check = self._checks.pop(0) if self._checks else FakeCheck(**self._default)
        self.started.append(check)
        return check

    def step(self, seconds=0.1, frame=FRAME):
        self.now += seconds
        self.session.advance(frame)

    def run(self, seconds, step=0.1, frame=FRAME):
        end = self.now + seconds
        while self.now < end and not self.session.finished:
            self.step(step, frame)


def test_stops_at_four_captures():
    h = Harness(default={"matches": 1})
    h.run(20)
    assert h.finished()
    assert len(h.saved) == 4
    assert h.now < 5


def test_captures_are_at_least_a_second_apart():
    h = Harness(default={"matches": 1})
    saved_at = []
    while not h.session.finished:
        before = len(h.saved)
        h.step()
        saved_at += [h.now] * (len(h.saved) - before)
    assert all(b - a >= 0.99 for a, b in pairwise(saved_at))


def test_slow_checks_still_give_four_captures():
    """Checks that take three seconds, as dlib does on a CPU."""
    checks = [FakeCheck(done=False) for _ in range(4)]
    h = Harness(*checks, max_checks=4)
    started_at = []
    while not h.session.finished and h.now < 20:
        h.step()
        started_at += [h.now] * (len(h.started) - len(started_at))
        for check, start in zip(checks, started_at, strict=False):
            check.done = h.now - start >= 3
    assert len(h.saved) == 4


def test_closes_five_seconds_after_first_match_without_a_face():
    h = Harness(FakeCheck())
    h.step()
    h.step(frame=None)
    h.run(4.8, frame=None)
    assert not h.finished()
    h.run(1, frame=None)
    assert h.finished()
    assert len(h.saved) == 1


def test_late_non_match_does_not_keep_the_session_open():
    """The hang: a match, then a non-match that finishes last."""
    late = FakeCheck(matches=0, done=False)
    h = Harness(FakeCheck(), late)
    h.step()
    h.step(1)
    late.done = True
    h.run(10, frame=None)
    assert h.finished()
    assert len(h.saved) == 1


def test_gives_up_after_thirty_seconds_and_saves_nothing():
    h = Harness()
    h.run(29.5)
    assert not h.finished()
    h.run(1)
    assert h.finished()
    assert h.saved == []


def test_a_check_that_never_finishes_does_not_block():
    h = Harness(default={"done": False})
    h.run(31)
    assert h.finished()


def test_limits_running_checks():
    h = Harness(default={"done": False}, max_checks=2)
    h.run(5)
    assert len(h.started) == 2


@pytest.mark.parametrize("error", [ValueError("dlib"), OSError("worker")])
def test_a_crashing_check_is_a_non_match(error, caplog):
    h = Harness(FakeCheck(error=error), FakeCheck())
    h.run(2)
    assert len(h.saved) == 1
    assert "Check failed" in caplog.text
