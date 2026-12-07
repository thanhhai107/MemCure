"""All tests use local deterministic fixtures and never call external APIs."""

from dataclasses import replace
from pathlib import Path

import pytest

import memcure.experiment.runtime as runtime
from fakes import register_mocks
from memcure.experiment.config import load_config

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures"
_default_registry = runtime.default_registry


def default_registry():
    registry = _default_registry()
    register_mocks(registry)
    return registry


runtime.default_registry = default_registry


@pytest.fixture
def debug_config(tmp_path):
    config = load_config(FIXTURES / "configs/experiments/debug.yaml")
    return replace(config, run=replace(config.run, output_dir=str(tmp_path / "outputs")))
