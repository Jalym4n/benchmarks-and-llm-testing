"""Minimal progress reporting: an in-place bar on a TTY, periodic lines otherwise."""
from __future__ import annotations

import sys
import time


class Progress:
    def __init__(self, total: int, label: str = "run", stream=None, every_s: float = 15.0, quiet: bool = False):
        self.total = max(total, 0)
        self.label = label
        self.stream = stream or sys.stderr
        self.every_s = every_s
        self.quiet = quiet
        self.done = 0
        self.errors = 0
        self.cost = 0.0
        self.t0 = time.monotonic()
        self._last = 0.0
        self._last_pct_bucket = -1
        self.tty = hasattr(self.stream, "isatty") and self.stream.isatty()

    def update(self, ok: bool = True, cost: float | None = None):
        self.done += 1
        if not ok:
            self.errors += 1
        if cost:
            self.cost += cost
        self._maybe_print()

    def _line(self) -> str:
        el = time.monotonic() - self.t0
        pct = 100.0 * self.done / self.total if self.total else 100.0
        eta = (el / self.done * (self.total - self.done)) if self.done else 0.0
        bar_w = 24
        filled = int(bar_w * pct / 100)
        bar = "#" * filled + "-" * (bar_w - filled)
        cost = f" cost=${self.cost:.4f}" if self.cost else ""
        return (f"[{self.label}] [{bar}] {self.done}/{self.total} ({pct:5.1f}%) err={self.errors}{cost} "
                f"elapsed={_fmt(el)} eta={_fmt(eta)}")

    def _maybe_print(self, force: bool = False):
        if self.quiet:
            return
        now = time.monotonic()
        if self.tty:
            if force or now - self._last > 0.2 or self.done == self.total:
                self.stream.write("\r" + self._line())
                self.stream.flush()
                self._last = now
            return
        bucket = int(10 * self.done / self.total) if self.total else 10
        if force or bucket != self._last_pct_bucket or now - self._last > self.every_s:
            self.stream.write(self._line() + "\n")
            self.stream.flush()
            self._last = now
            self._last_pct_bucket = bucket

    def close(self):
        if self.quiet:
            return
        if self.tty:
            self.stream.write("\r" + self._line() + "\n")
        else:
            self._maybe_print(force=True)
        self.stream.flush()


def _fmt(s: float) -> str:
    s = int(s)
    h, r = divmod(s, 3600)
    m, s = divmod(r, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"
