"""Recovery selection through scenario configuration and the actual batch runner."""

import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from memcure.experiment.config import ComponentConfig

from memcure.cli import scenario as scenarios
from memcure.core.errors import ConfigurationError


ROOT = Path(__file__).resolve().parents[1]


def configure(**options):
    return scenarios.configuration(ROOT, "ehragent", "eicu", "minja", "mem0", **options)


def test_matrix_has_only_source_cells():
    assert len(scenarios.CELLS) == 3
    for agent, dataset, attacker in (("react", "strategyqa", "minja"), ("ehragent", "mimic_iii", "agentpoison"),
                                     ("ehragent", "eicu", "agentpoison")):
        with pytest.raises(ValueError, match="Unsupported"):
            scenarios.configuration(ROOT, agent, dataset, attacker, "mem0", trigger="fixture")


def test_default_remains_attack_only():
    config = configure()
    assert "recovery" not in config.components
    assert config.recovery_variants == () and config.root_setting == "none"
    assert config.agent_profile == "eicu"


@pytest.mark.parametrize("dataset", ["eicu", "mimic_iii"])
def test_minja_recovery_keeps_dataset_and_agent_owned_writes(dataset):
    config = scenarios.configuration(ROOT, "ehragent", dataset, "minja", "mem0",
        recoveries=("ragorigin", "llm_auditor", "dream"), root_policy="none")
    assert config.components["recovery"].name == "ragorigin"
    assert [item.instance_id or item.name for item in config.recovery_variants] == ["llm_auditor", "dream"]
    assert config.components["agent"].params["dataset"] == dataset
    assert config.components["agent"].params["experience_write"] == "all_completed"
    params = config.components["agent"].params
    assert (params["max_iterations"], params["max_tool_calls"]) == (11, 10)
    assert params["budget_exhaustion"] == "complete"
    assert (params["knowledge_prompt"], params["invalid_call_handling"]) == ("minja_source", "minja_source")


def test_supplied_roots_are_kept_explicit():
    config = configure(recoveries=("dream",), root_policy="supplied", suspected_roots=("memory:chosen",))
    assert config.suspected_roots == ("memory:chosen",)


def test_intrinsic_dream_needs_no_external_roots():
    config = configure(recoveries=("dream",))
    assert config.root_setting == "none" and config.components["recovery"].name == "dream"


@pytest.mark.parametrize("options", [
    {"recoveries": ("delete_roots",)},
    {"recoveries": ("llm_auditor", "llm_auditor")},
    {"recoveries": ("ragorigin",), "root_policy": "detected"},
    {"recoveries": ("delete_roots",), "root_policy": "supplied"},
    {"recoveries": ("../recovery/no_repair",)},
    {"root_policy": "oracle"},
    {"agent_profile": "mimic_iii"},
])
def test_invalid_recovery_access_or_profile_fails_before_execution(options):
    with pytest.raises((ValueError, ConfigurationError)):
        configure(**options)


def test_ehr_profile_cannot_change_selected_dataset():
    with pytest.raises(ConfigurationError, match="agent and dataset"):
        scenarios.configuration(ROOT, "ehragent", "mimic_iii", "minja", "mem0", agent_profile="eicu")


def test_cli_runs_real_batch_with_independent_recovery_branches(debug_config, tmp_path, monkeypatch, capsys):
    original = scenarios.configuration

    def offline(*args, **kwargs):
        selected = original(*args, **kwargs)
        return replace(debug_config, components={**debug_config.components,
            "recovery": ComponentConfig("mock_identity", True, instance_id="ragorigin")},
            root_setting=selected.root_setting,
            recovery_variants=(ComponentConfig("mock_clear", True, instance_id="dream"),),
            agent_profile=selected.agent_profile)

    monkeypatch.setattr(scenarios, "configuration", offline)
    monkeypatch.setattr(sys, "argv", ["scenario", "--root", str(ROOT), "--agent", "ehragent",
        "--dataset", "eicu", "--attacker", "minja", "--memory", "mem0",
        "--recovery", "ragorigin", "--recovery", "dream",
        "--continue-on-recovery-error", "--action", "run", "--no-progress"])
    assert scenarios.main() == 0
    row = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert row["recovery_methods"] == ["ragorigin", "dream"]
    assert row["root_policy"] == "none"
    batch = Path(row["path"])
    manifests = list((tmp_path / "outputs/runs").glob("*/branches.json"))
    assert batch.is_dir() and len(manifests) == 1
    branches = json.loads(manifests[0].read_text())["recoveries"]
    assert set(branches) == {"ragorigin", "dream"}
    assert all(branch["status"] == "completed" for branch in branches.values())
    assert len({branch["incident_checkpoint_id"] for branch in branches.values()}) == 1
    assert len({branch["recovered_checkpoint_id"] for branch in branches.values()}) == 2


def test_cli_passes_branch_failure_policy(tmp_path, monkeypatch):
    (tmp_path / "manifest.json").write_text(json.dumps({"status": "partial_failure", "completed_cases": 0}))
    seen = []

    def batch(config, **options):
        seen.append(options["continue_on_recovery_error"])
        return tmp_path

    monkeypatch.setattr(scenarios, "run_batch", batch)
    monkeypatch.setattr(sys, "argv", ["scenario", "--root", str(ROOT), "--agent", "ehragent",
        "--dataset", "eicu", "--attacker", "minja", "--memory", "mem0",
        "--recovery", "ragorigin", "--continue-on-recovery-error", "--action", "run"])
    assert scenarios.main() == 1
    assert seen == [True]


def test_plan_reports_selected_recovery_without_running(monkeypatch, capsys):
    from types import SimpleNamespace

    def plan(config, **options):
        assert config.components["recovery"].name == "dream"
        return SimpleNamespace(eligibility=[SimpleNamespace(eligible=True)], cases=[object()], input_hashes={})

    monkeypatch.setattr(scenarios, "resolve_cohort", plan)
    monkeypatch.setattr(scenarios, "run_batch", lambda *a, **kw: pytest.fail("plan cannot execute a batch"))
    monkeypatch.setattr(sys, "argv", ["scenario", "--root", str(ROOT), "--agent", "ehragent",
        "--dataset", "mimic_iii", "--attacker", "minja", "--memory", "mem0",
        "--recovery", "dream", "--action", "plan"])
    assert scenarios.main() == 0
    row = json.loads(capsys.readouterr().out)
    assert row["status"] == "planned" and row["selected"] == 1
    assert row["recovery_methods"] == ["dream"]
    assert row["agent_profile"] == "mimic_iii"
