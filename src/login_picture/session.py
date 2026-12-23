"""The rules of a recognition session, independent of camera and processes."""

import logging
import time
from collections.abc import Callable
from typing import Protocol

from numpy import ndarray

from login_picture.check import CheckResult
from login_picture.pose import MAX_ANGLE

__all__ = [
    "AFTER_FIRST_MATCH",
    "CAPTURE_SPACING",
    "DRAIN_TIMEOUT",
    "GIVE_UP_AFTER",
    "MAX_CAPTURES",
    "RecognitionSession",
    "RunningCheck",
]

MAX_CAPTURES = 4
CAPTURE_SPACING = 1.0
GIVE_UP_AFTER = 30.0
AFTER_FIRST_MATCH = 5.0
# how long closing waits for running checks while nothing has been saved
DRAIN_TIMEOUT = 10.0

logger = logging.getLogger(__name__)


class RunningCheck(Protocol):
    """A running check, such as the ``AsyncResult`` of a process pool."""

    def ready(self) -> bool:
        """Whether the result is available."""

    def wait(self, timeout: float) -> None:
        """Block until the result is available, at most for ``timeout`` seconds."""

    def get(self) -> CheckResult:
        """Return the result of the check."""


class RecognitionSession:
    """
    Decide which frames to check, which to save and when to stop.

    Call :meth:`advance` for every camera tick until :attr:`finished`, and
    :meth:`close` when stopping earlier. Matches facing the camera are saved. If
    there is none, closing saves the match that looked away the least.
    """

    def __init__(
        self,
        start_check: Callable[[ndarray], RunningCheck],
        save: Callable[[ndarray, ndarray | None], None],
        max_checks: int,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._start_check = start_check
        self._save = save
        self._max_checks = max_checks
        self._clock = clock
        self._pending: list[tuple[RunningCheck, ndarray]] = []
        self._captures = 0
        self._reserve: tuple[CheckResult, ndarray] | None = None
        self._next_check_at = clock()
        self._deadline = clock() + GIVE_UP_AFTER
        self.finished = False

    def advance(self, frame: ndarray | None) -> None:
        """
        Take the next step.

        ``frame`` is a frame showing a face, or ``None`` if there is none.
        Running checks and time limits are handled either way.
        """
        if self.finished:
            return
        self._collect()
        now = self._clock()
        if self._captures >= MAX_CAPTURES or now >= self._deadline:
            self.close()
        elif frame is not None and self._can_check(now):
            # spacing the checks also spaces the captures
            self._next_check_at = now + CAPTURE_SPACING
            self._pending.append((self._start_check(frame), frame))

    def close(self) -> None:
        """End the session, saving the reserve if nothing else was saved."""
        if self.finished:
            return
        if not self._captures:
            self._wait_for_checks()
        self._collect()
        if not self._captures and self._reserve:
            result, frame = self._reserve
            self._save(frame, result.encoding)
        self.finished = True

    def _wait_for_checks(self) -> None:
        """Give running checks a chance, one of them may show the owner."""
        until = self._clock() + DRAIN_TIMEOUT
        for check, _ in self._pending:
            check.wait(max(until - self._clock(), 0))

    def _can_check(self, now: float) -> bool:
        return now >= self._next_check_at and len(self._pending) < self._max_checks

    def _collect(self) -> None:
        done = [pending for pending in self._pending if pending[0].ready()]
        for pending in done:
            self._pending.remove(pending)
            self._handle(*pending)

    def _handle(self, check: RunningCheck, frame: ndarray) -> None:
        try:
            result = check.get()
        except Exception:  # a broken check must not end the session
            logger.exception("Check failed")
            return
        if not result.matched or self._captures >= MAX_CAPTURES:
            return
        if result.angle > MAX_ANGLE:
            if not self._reserve or result.angle < self._reserve[0].angle:
                self._reserve = result, frame
            return
        if not self._captures:
            self._deadline = self._clock() + AFTER_FIRST_MATCH
        self._captures += 1
        self._save(frame, result.encoding)
