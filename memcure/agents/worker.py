"""Bounded cleanup of agent worker processes."""

import os
import signal
import subprocess


def stop_process(process):
    if process.poll() is None:
        if os.name == "nt":
            try:
                subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], timeout=10,
                               capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
            except subprocess.TimeoutExpired:
                pass
            if process.poll() is None:
                process.terminate()
        else:
            os.killpg(process.pid, signal.SIGKILL)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
