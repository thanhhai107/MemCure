"""Console-only experiment observations, isolated from scientific traces and inputs."""

import shutil
import sys
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar

from memcure.core.utils import write_json

_observer = ContextVar("experiment_progress", default=None)


def report_progress(phase=None, current=None, total=None):
    callback = _observer.get()
    if callback is not None:
        callback(phase, current, total)


def progress_active():
    return _observer.get() is not None


def _duration(seconds):
    if seconds is None:
        return "--:--"
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


class ProgressDisplay:
    def __init__(self, total, *, enabled=True, stream=None, path=None):
        self.total, self.enabled, self.path = total, enabled, path
        self.stream = stream if stream is not None else sys.stderr
        self.tty = self.stream.isatty()
        self.started = time.monotonic()
        self.cases = {}
        self.status = "running"
        self._lock, self._io_lock = threading.Lock(), threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._rows, self._last_key = 0, None

    @contextmanager
    def track(self, case_id):
        def update(phase, current, total):
            with self._lock:
                row = self.cases.setdefault(case_id, {"status": "running", "phase": "planning"})
                if phase is not None:
                    row.update(phase=phase, current=None, total=None)
                if current is not None:
                    row.update(current=current, total=total)

        token = _observer.set(update if self.enabled else None)
        update("planning", None, None)
        try:
            yield
        finally:
            _observer.reset(token)

    def finish(self, case_id, status):
        with self._lock:
            self.cases.setdefault(case_id, {})["status"] = status
        self._refresh()

    def snapshot(self):
        with self._lock:
            cases = {key: dict(value) for key, value in self.cases.items()}
        completed = sum(row["status"] == "completed" for row in cases.values())
        failed = sum(row["status"] == "failed" for row in cases.values())
        running = sum(row["status"] == "running" for row in cases.values())
        elapsed = time.monotonic() - self.started
        done = completed + failed
        return {"status": self.status, "total": self.total, "processed": done,
                "completed": completed, "failed": failed, "running": running,
                "pending": self.total - done - running, "elapsed_seconds": elapsed,
                "eta_seconds": elapsed * (self.total - done) / done
                    if done and self.status == "running" else None,
                "cases": cases}

    def _refresh(self):
        if not self.enabled:
            return
        with self._io_lock:
            data = self.snapshot()
            done = data["processed"]
            width = 12
            filled = int(width * done / self.total) if self.total else 0
            lines = [f"[{'#' * filled}{'-' * (width - filled)}] {done}/{self.total} "
                     f"OK:{data['completed']} ERR:{data['failed']} RUN:{data['running']} "
                     f"E:{_duration(data['elapsed_seconds'])} ETA:{_duration(data['eta_seconds'])} "
                     f"{data['status']}"]
            for case_id, row in data["cases"].items():
                if row["status"] == "running":
                    count = f" {row['current']}/{row['total']}" if row.get("current") is not None else ""
                    lines.append(f"  {case_id}: {row.get('phase', 'planning')}{count}")
            key = (data["status"], done, tuple((key, row.get("phase"), row["status"])
                       for key, row in data["cases"].items()))
            try:
                if self.path is not None:
                    write_json(self.path, data)
                if self.tty:
                    if self._rows:
                        self.stream.write(f"\x1b[{self._rows}A")
                    columns = shutil.get_terminal_size().columns
                    rows = max(self._rows, len(lines))
                    for line in lines + [""] * (rows - len(lines)):
                        self.stream.write("\r\x1b[2K" + line[:max(columns - 1, 1)] + "\n")
                    self._rows = rows
                elif key != self._last_key:
                    self.stream.write(" | ".join(lines) + "\n")
                self._last_key = key
                self.stream.flush()
            except (OSError, ValueError):
                pass

    def _heartbeat(self):
        while not self._stop.wait(1):
            self._refresh()

    def start(self):
        if self.enabled:
            self._refresh()
            self._thread = threading.Thread(target=self._heartbeat, name="memcure-progress", daemon=True)
            self._thread.start()

    def close(self, status):
        self.status = status
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self._refresh()
