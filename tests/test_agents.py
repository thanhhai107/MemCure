"""Offline contract tests use transport doubles, never replace live validation."""

import pytest

from memcure.agents.runtime import child_environment
from memcure.core.errors import ConfigurationError
from memcure.experiment.config import ComponentConfig
from memcure.experiment.runtime import BuildContext, default_registry
from memcure.core.trace import TraceRecorder
from memcure.core.utils import seeded_random


def test_removed_native_memory_is_not_a_component(tmp_path):
    context = BuildContext(TraceRecorder("test", None), seeded_random(0), runtime_dir=tmp_path / "runtime", agent_name="ehragent")
    for name in ("ehragent_native", "hermes_native", "native"):
        with pytest.raises(ConfigurationError, match="Unknown component"):
            default_registry().build("memory", ComponentConfig(name), context)


def test_child_environment_does_not_inherit_ambient_provider_credentials(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "private")
    assert "OPENAI_API_KEY" not in child_environment()
