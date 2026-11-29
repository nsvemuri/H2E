"""Line-oriented progress logging that stays visible in pipes and long OCR calls."""

from __future__ import annotations

import threading
import time
from datetime import datetime


def log(message: str) -> None:
    """Print a flushed timestamped line. Safe while a subprocess is not a rich TTY."""
    stamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{stamp}] {message}", flush=True)


class Heartbeat:
    """Repeat a status line until a blocking OCR or model call returns."""

    def __init__(self, message: str, interval: float = 10.0) -> None:
        self.message = message
        self.interval = interval
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._started = 0.0

    def __enter__(self) -> "Heartbeat":
        self._started = time.monotonic()
        self._thread = threading.Thread(target=self._loop, name="h2e-heartbeat", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            elapsed = time.monotonic() - self._started
            log(f"{self.message} — {elapsed:.0f}s elapsed, still working")
