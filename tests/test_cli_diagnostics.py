"""CLI checks remain offline until explicitly run and preserve failure status."""

import runpy
import sys
from pathlib import Path

import pytest

import memcure.cli.check_memory as memory

from memcure.cli import commands as cli


@pytest.mark.parametrize("command, option", [("setup", "--install"), ("check-memory", "--memory")])
def test_subcommand_help_needs_no_workspace_or_credentials(command, option, monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENAI_COMPATIBLE_API_KEY", raising=False)
    monkeypatch.delenv("EMBEDDING_API_KEY", raising=False)
    with pytest.raises(SystemExit) as error:
        cli.main([command, "--help"])
    assert error.value.code == 0
    assert option in capsys.readouterr().out
    assert not (tmp_path / ".cache").exists()
    assert not (tmp_path / "outputs").exists()


@pytest.mark.parametrize("arguments", [
    ["--agent", "react", "--memory", "mem0", "--structured-output-mode", "json_object"],
    ["--agent", "react", "--memory", "flat"],
])
def test_unsupported_checks_reject_before_loading_credentials(arguments, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)

    def forbidden(*args, **kwargs):
        raise AssertionError("An invalid command reached environment loading")

    monkeypatch.setattr(memory, "load_env_file", forbidden)
    with pytest.raises(SystemExit) as error:
        cli.main(["check-memory", *arguments])
    assert error.value.code == 2
    assert not (tmp_path / "outputs").exists()


def test_module_entrypoint_exits_with_failed_check_status(monkeypatch):
    monkeypatch.setattr(memory, "main", lambda: 1)
    original = ["memcure", "check-memory", "--agent", "react", "--memory", "mem0"]
    monkeypatch.setattr(sys, "argv", original)
    with pytest.raises(SystemExit) as error:
        runpy.run_path(str(Path(cli.__file__)), run_name="__main__")
    assert error.value.code == 1
    assert sys.argv is original


