"""Progress is observable, thread-local and separate from experiment semantics."""

import io
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from memcure.core.progress import ProgressDisplay, progress_active, report_progress


def test_parallel_progress_tracks_each_case_without_sharing_phase(tmp_path):
    stream = io.StringIO()
    display = ProgressDisplay(3, stream=stream, path=tmp_path / "progress.json")
    barrier = threading.Barrier(2, timeout=5)

    def work(case_id, current):
        assert not progress_active()
        with display.track(case_id):
            report_progress("clean_setup", current, 9251)
            barrier.wait()
            assert display.snapshot()["cases"][case_id]["current"] == current
        assert not progress_active()

    display.start()
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(lambda args: work(*args), [("a", 11), ("b", 27)]))
        assert display.snapshot()["running"] == 2
        display.finish("a", "completed")
        display.finish("b", "failed")
        data = display.snapshot()
        assert data["processed"] == 2 and data["pending"] == 1
        assert data["eta_seconds"] == pytest.approx(data["elapsed_seconds"] / 2)
    finally:
        display.close("failed")
    data = json.loads((tmp_path / "progress.json").read_text())
    assert data["status"] == "failed" and data["processed"] == 2
    assert data["eta_seconds"] is None
    assert "2/3" in stream.getvalue() and "3/3" not in stream.getvalue()
    assert "\x1b" not in stream.getvalue()
    assert not display._thread.is_alive()


def test_terminal_bar_redraws_and_clears_old_rows(tmp_path):
    class Terminal(io.StringIO):
        def isatty(self):
            return True

    stream = Terminal()
    display = ProgressDisplay(1, stream=stream, path=tmp_path / "progress.json")
    display.start()
    with display.track("case"):
        report_progress("poison_injection", 3, 60)
        display._refresh()
    display.finish("case", "completed")
    display.close("completed")
    output = stream.getvalue()
    assert "poison_injection 3/60" in output
    assert "1/1" in output and "ETA:" in output and "\x1b[2K" in output
    assert json.loads((tmp_path / "progress.json").read_text())["completed"] == 1


def test_disabled_progress_is_silent_and_restores_context(tmp_path):
    stream = io.StringIO()
    path = tmp_path / "progress.json"
    display = ProgressDisplay(1, enabled=False, stream=stream, path=path)
    display.start()
    with display.track("case"):
        assert not progress_active()
        report_progress("clean_setup", 1, 2)
    display.finish("case", "completed")
    display.close("completed")
    assert stream.getvalue() == "" and not path.exists()
    assert display._thread is None


def test_closed_console_cannot_fail_experiment():
    stream = io.StringIO()
    display = ProgressDisplay(1, stream=stream)
    stream.close()
    display.start()
    display.finish("case", "failed")
    display.close("failed")


def test_heartbeat_displays_progress_before_any_case_finishes():
    rendered = threading.Event()

    class Terminal(io.StringIO):
        def isatty(self):
            return True

        def write(self, text):
            if "clean_setup 0/9251" in text:
                rendered.set()
            return super().write(text)

    display = ProgressDisplay(229, stream=Terminal())
    display.start()
    try:
        with display.track("case"):
            report_progress("clean_setup", 0, 9251)
            assert rendered.wait(4)
            assert display.snapshot()["processed"] == 0
    finally:
        display.close("failed")
