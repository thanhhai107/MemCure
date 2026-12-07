"""DREAM specification checks; task success is not an implementation oracle."""

import math

import pytest

from memcure.recovery.base import RecoveryInput
from memcure.recovery.dream import DREAM
from memcure.core.schemas import AgentState
from fakes import MockMemory
from memcure.core.trace import TraceRecorder


def evidence(memory):
    return RecoveryInput(AgentState(), memory, (), ())


@pytest.mark.parametrize("scale", [1., 30.])
def test_equation_4_uses_absolute_coordinate_noise(monkeypatch, scale):
    memory = MockMemory(TraceRecorder("coordinate-noise", None))
    memory.add("fact")
    memory.recovery_embed = lambda texts: [[scale, 0., 0., 0.] for _ in texts]
    import numpy as np
    calls = []
    def noise(rng, sigma, shape):
        calls.append((sigma, shape))
        return np.full(shape, sigma)
    monkeypatch.setattr("memcure.recovery.dream._noise", noise)
    result = DREAM(iterations=1).recover(evidence(memory))
    assert calls == [(.30, (1, 4))]
    assert result.diagnostics["noise_distribution"] == "iid_gaussian_per_coordinate"
    assert result.diagnostics["implementation_assumptions"]["source"] == "explicit_configuration_not_paper_verified_initialization"
    assert result.diagnostics["historical_query_key_coverage_complete"] is False


@pytest.mark.parametrize("utility,expected", [(.5, math.exp(-.2 * .5)), (.50001, 1.)])
def test_equations_11_to_13_keep_strict_utility_threshold(utility, expected):
    memory = MockMemory(TraceRecorder("strict-threshold", None))
    row = memory.add("fact")
    memory.recovery_embed = lambda texts: [[1., 0.] for _ in texts]
    result = DREAM(iterations=1, sigma=0, initial_utility=utility).recover(evidence(memory))
    assert memory.recovery_policy["weights"][row.id] == pytest.approx(expected)
    assert result.diagnostics["reconsolidation_updates"] == int(utility > .5)
    assert result.diagnostics["online_feedback_events"] == 0
    assert result.diagnostics["cold_start_without_feedback"] is True


def test_an_empty_store_is_a_no_op():
    memory = MockMemory(TraceRecorder("empty", None))
    memory.recovery_embed = lambda texts: [[1., 0.] for _ in texts]
    result = DREAM(iterations=2).recover(evidence(memory))
    assert result.operations == () and memory.recovery_policy["weights"] == {}



def test_a_negative_sensitivity_is_accepted():
    assert DREAM(sensitivity=-.8).sensitivity == -.8


def test_the_reversed_competitiveness_is_off_unless_asked():
    assert DREAM().reversed_competitiveness is False and DREAM(reversed_competitiveness=True).reversed_competitiveness is True
