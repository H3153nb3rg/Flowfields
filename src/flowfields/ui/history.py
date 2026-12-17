"""Undo and redo for parameter edits."""

from __future__ import annotations

import copy
import time

from ..params import Params


class History:
    """Undo and redo. Consecutive edits of one control within a second merge,
    so one slider drag is one undo step."""

    def __init__(self, p: Params):
        self.items = [copy.deepcopy(p)]
        self.pos = 0
        self._last = ("", 0.0)

    def push(self, p: Params, key: str = "") -> None:
        now = time.monotonic()
        merge = key and key == self._last[0] and now - self._last[1] < 1.0 and self.pos > 0
        del self.items[self.pos + 1:]
        if merge:
            self.items[self.pos] = copy.deepcopy(p)
        else:
            self.items.append(copy.deepcopy(p))
            self.pos += 1
        self._last = (key, now)

    def undo(self) -> Params | None:
        if self.pos == 0:
            return None
        self.pos -= 1
        self._last = ("", 0.0)
        return copy.deepcopy(self.items[self.pos])

    def redo(self) -> Params | None:
        if self.pos >= len(self.items) - 1:
            return None
        self.pos += 1
        return copy.deepcopy(self.items[self.pos])
