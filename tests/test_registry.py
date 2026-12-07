import pytest

from memcure.core.errors import ConfigurationError
from memcure.experiment.config import ComponentConfig
from memcure.experiment.runtime import BuildContext, Registry, default_registry
from memcure.core.trace import TraceRecorder
from memcure.core.utils import seeded_random


def context():
    return BuildContext(TraceRecorder("test", None), seeded_random(0))


def test_registry_construction_and_duplicate_guard():
    registry = Registry()
    registry.register("test", "local", lambda config, context: {"answer": 42})
    assert registry.build("test", ComponentConfig("local"), context()) == {"answer": 42}
    with pytest.raises(ConfigurationError, match="Duplicate"):
        registry.register("test", "local", lambda config, context: None)
    with pytest.raises(ConfigurationError, match="Unknown"):
        registry.build("test", ComponentConfig("absent"), context())


def test_registry_cannot_silently_enable_mock():
    registry = default_registry()
    for config, debug in [(ComponentConfig("mock", True), False), (ComponentConfig("mock"), True)]:
        with pytest.raises(ConfigurationError, match="Mock"):
            registry.build("memory", config, context(), debug=debug)
    memory = registry.build("memory", ComponentConfig("mock", True), context(), debug=True)
    assert memory.snapshot() == []
