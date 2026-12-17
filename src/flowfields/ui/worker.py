"""A background worker that always computes the newest request.

While you drag a slider the UI submits a request per frame. The worker skips
everything but the latest one, so the preview never lags behind a queue."""

from __future__ import annotations

import threading
import traceback
from typing import Any, Callable


class LatestWorker:
    def __init__(self, fn: Callable[[Any], Any], name: str = "worker"):
        self._fn = fn
        self._cond = threading.Condition()
        self._pending: tuple[int, Any] | None = None
        self._result: tuple[int, Any, str | None] | None = None
        self._next_id = 0
        self._stop = False
        self.busy = False
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def submit(self, job: Any) -> int:
        with self._cond:
            self._next_id += 1
            self._pending = (self._next_id, job)
            self._cond.notify()
            return self._next_id

    @property
    def working(self) -> bool:
        """True while a job is running or waiting."""
        return self.busy or self._pending is not None

    def poll(self) -> tuple[int, Any, str | None] | None:
        """Return (job id, result, error text) once, or None if nothing new."""
        with self._cond:
            r, self._result = self._result, None
            return r

    def wait(self, timeout: float = 30.0) -> tuple[int, Any, str | None] | None:
        """Block until the newest submitted job is done (for tests and scripts)."""
        with self._cond:
            self._cond.wait_for(
                lambda: self._pending is None and not self.busy and self._result is not None, timeout)
        return self.poll()

    def stop(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify_all()

    def _run(self) -> None:
        while True:
            with self._cond:
                self._cond.wait_for(lambda: self._pending is not None or self._stop)
                if self._stop:
                    return
                job_id, job = self._pending
                self._pending = None
                self.busy = True
            try:
                result, err = self._fn(job), None
            except Exception:
                result, err = None, traceback.format_exc(limit=3)
            with self._cond:
                self.busy = False
                # Drop the result if a newer request already arrived.
                if self._pending is None:
                    self._result = (job_id, result, err)
                self._cond.notify_all()
