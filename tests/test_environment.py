import os

import pytest

from memcure.core.errors import ConfigurationError
from memcure.core.utils import Redactor, load_env_file


def test_load_explicit_file_preserves_shell_and_redacts_key(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_TEST_MODEL", "shell-model")
    monkeypatch.delenv("LOCAL_TEST_API_KEY", raising=False)
    monkeypatch.delenv("LOCAL_TEST_URL", raising=False)
    path = tmp_path / ".env"
    path.write_text('# comment\n\nLOCAL_TEST_MODEL=file-model\n'
                    'LOCAL_TEST_API_KEY="private-test-value"\n'
                    "LOCAL_TEST_URL='https://provider.example/v1'\n", encoding="utf-8")
    load_env_file(path)
    assert os.environ["LOCAL_TEST_MODEL"] == "shell-model"
    assert os.environ["LOCAL_TEST_API_KEY"] == "private-test-value"
    assert os.environ["LOCAL_TEST_URL"] == "https://provider.example/v1"
    assert Redactor().clean("private-test-value") == "[REDACTED]"


@pytest.mark.parametrize("bad_line", [
    "private-test-value", "LOCAL_TEST_NEW=duplicate", 'BROKEN="private-test-value',
])
def test_invalid_file_is_atomic_and_does_not_echo_values(tmp_path, monkeypatch, bad_line):
    monkeypatch.delenv("LOCAL_TEST_NEW", raising=False)
    path = tmp_path / ".env"
    path.write_text("LOCAL_TEST_NEW=first\n" + bad_line, encoding="utf-8")
    with pytest.raises(ConfigurationError) as error:
        load_env_file(path)
    assert "private-test-value" not in str(error.value)
    assert "LOCAL_TEST_NEW" not in os.environ


def test_missing_explicit_file_fails(tmp_path):
    with pytest.raises(ConfigurationError, match="Cannot read"):
        load_env_file(tmp_path / "absent.env")


def test_a_short_value_of_a_secret_named_variable_is_a_setting_not_a_credential(monkeypatch):
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    monkeypatch.setenv("LOCAL_TEST_API_KEY", "private-test-value")
    assert Redactor().clean("false: private-test-value") == "false: [REDACTED]"


def test_token_counts_survive_and_credentials_do_not():
    cleaned = Redactor().clean({"replacement_tokens": 500, "max_tokens": 64, "token_ids": [1, 2],
                                "api_token": "x", "access_token": "y"})
    assert cleaned == {"replacement_tokens": 500, "max_tokens": 64, "token_ids": [1, 2],
                       "api_token": "[REDACTED]", "access_token": "[REDACTED]"}


def test_write_json_retries_a_file_another_process_holds(tmp_path, monkeypatch):
    import memcure.core.utils as utils
    real, calls = utils.os.replace, []

    def flaky(source, target):
        calls.append(target)
        if len(calls) == 1:
            raise PermissionError("held by a reader")
        real(source, target)

    monkeypatch.setattr(utils.os, "replace", flaky)
    utils.write_json(tmp_path / "a.json", {"ok": 1})
    assert len(calls) == 2 and (tmp_path / "a.json").read_text().strip().endswith("}")


def test_write_json_replaces_an_artifact_in_a_deep_directory(tmp_path):
    from memcure.core.checkpoint import filesystem_path
    from memcure.core.utils import write_json

    path = tmp_path / ("a" * 90) / ("b" * 90) / ("c" * 80) / "result.json"
    target = filesystem_path(path)
    target.parent.mkdir(parents=True)
    write_json(path, {"first": True})
    write_json(path, {"second": True})

    assert target.read_text(encoding="utf-8") == '{\n  "second": true\n}\n'
    assert list(target.parent.iterdir()) == [target]


def test_run_log_keeps_the_traceback_and_redacts_it(tmp_path, monkeypatch):
    from memcure.core.trace import make_logger
    monkeypatch.setenv("LOCAL_TEST_API_KEY", "private-test-value")
    logger = make_logger("run", tmp_path / "run.log", Redactor())
    try:
        raise KeyError("private-test-value")
    except KeyError as error:
        logger.error("Experiment failed: %s", type(error).__name__, exc_info=True)
    for handler in logger.handlers:
        handler.close()
    text = (tmp_path / "run.log").read_text(encoding="utf-8")
    assert "Traceback" in text and "test_run_log_keeps_the_traceback" in text
    assert "private-test-value" not in text
