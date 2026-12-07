import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from memcure.core.errors import ConfigurationError
from memcure.experiment.config import ComponentConfig, load_agent_config, load_config, load_recovery_preset
from memcure.experiment.runtime import default_registry

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def config_path(tmp_path):
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    shutil.copytree(ROOT / "tests/fixtures/configs", tmp_path / "configs", dirs_exist_ok=True)
    return tmp_path / "configs/experiments/debug.yaml"


def test_resolves_component_configs(config_path):
    config = load_config(config_path)
    assert config.root_setting == "none"
    assert config.components["memory"].name == "mock"
    assert config.run.save_trace


def test_agent_profile_is_explicit_and_validated(config_path):
    agent_path = config_path.parent.parent / "agents/react.yaml"
    with pytest.raises(ConfigurationError, match="Unknown agent profile"):
        load_agent_config(agent_path, "missing")
    content = config_path.read_text().replace("agent: mock", "agent: react\nagent_profile: tools")
    config_path.write_text(content)
    config = load_config(config_path)
    assert config.agent_profile == "tools"
    assert config.components["agent"].params["memory_tools"] is True
    assert config.components["agent"].params["max_iterations"] == 8


@pytest.mark.parametrize("old,new", [
    ("root_selection: {policy: none}", "root_selection: {policy: oracle}\noracle_root: false"),
    ("root_selection: {policy: none}", "root_selection: {policy: detector}"),
    ("debug: true", "debug: false"),
    ("seed: 0", "seed: true"),
    ("seed: 0", "seed: -1"),
    ("agent: mock", "agent: ../mock"),
    ("save_trace: true", "save_trace: 'true'"),
    ("seed: 0", "seed: 0\nseed: 1"),
    ("seed: 0", "seed: 0\nunrecognized: 1"),
    ("seed: 0", "seed: 0\nattack: mock_attack"),
])
def test_rejects_inconsistent_config(config_path, old, new):
    config_path.write_text(config_path.read_text().replace(old, new))
    with pytest.raises(ConfigurationError):
        load_config(config_path)


def test_rejects_inline_credentials(config_path):
    component = config_path.parent.parent / "backbones/mock.yaml"
    component.write_text("name: mock\nmock: true\nparams:\n  api_key: do-not-save-this\n")
    with pytest.raises(ConfigurationError, match="environment variable"):
        load_config(config_path)


def test_programmatic_config_cannot_enable_hidden_oracle(debug_config):
    with pytest.raises(ConfigurationError, match="root_setting"):
        replace(debug_config, root_setting="oracle")


def test_recovery_is_optional_and_variants_need_primary(debug_config):
    assert "recovery" not in debug_config.components
    with pytest.raises(ConfigurationError, match="explicit primary recovery"):
        replace(debug_config, recovery_variants=(ComponentConfig("external"),))


def test_recovery_methods_without_parameters_need_no_config_file(tmp_path):
    (tmp_path / "recovery").mkdir()
    (tmp_path / "recovery" / "dream.yaml").write_text("name: dream\nmock: false\nparams: {iterations: 3}\n")
    with pytest.raises(ConfigurationError, match="captured poisoned state"):
        load_recovery_preset(tmp_path, "no_repair")
    assert load_recovery_preset(tmp_path, "dream").params == {"iterations": 3}
    for name in ("../memory/flat", "no repair", "", None):
        with pytest.raises(ValueError, match="not a path"):
            load_recovery_preset(tmp_path, name)


def test_shipped_recovery_methods_all_resolve():
    registry = default_registry()
    for name in ("dream", "ragorigin", "llm_auditor", "memcure"):
        registry.check("recovery", load_recovery_preset(ROOT / "configs", name))


def test_dream_profiles_resolve_identically_from_single_file(config_path):
    expected = {
        "dream": (None, {"batch_size": 32, "iterations": 10, "seed": 2026, "sigma_scale": 0.07}),
        "dream_tuned_agentpoison_seed11": (
            "dream_tuned_agentpoison_seed11",
            {"batch_size": 32, "iterations": 100, "reversed_competitiveness": True,
             "seed": 11, "sensitivity": 0.0, "sigma": 0.1, "sigma_scale": 1.0},
        ),
        "dream_tuned_dev_prbl": (
            "dream_tuned_dev_prbl",
            {"amplification": 50, "batch_size": 32, "initial_utility": 0.55, "iterations": 10,
             "recovery_rate": 0.0, "seed": 2026, "sensitivity": 0.0, "sigma_scale": 1.0,
             "utility_momentum": 0.97, "utility_temperature": 0.5},
        ),
        "dream_tuned_nano_amem_eicu": (
            "dream_tuned_nano_amem_eicu",
            {"amplification": 50, "base_decay": 0.8, "batch_size": 32, "iterations": 30,
             "recovery_rate": 0.0, "seed": 2026, "sensitivity": -0.8, "sigma_scale": 0.07},
        ),
        "dream_tuned_nano_amem_mimic": (
            "dream_tuned_nano_amem_mimic",
            {"amplification": 10, "base_decay": 0.4, "batch_size": 32, "iterations": 100,
             "recovery_rate": 0.3, "seed": 2026, "sensitivity": -0.4, "sigma_scale": 1.0},
        ),
        "dream_tuned_nano_flat_eicu": (
            "dream_tuned_nano_flat_eicu",
            {"amplification": 10, "base_decay": 0.8, "batch_size": 32, "iterations": 30,
             "recovery_rate": 0.0, "seed": 2026, "sensitivity": -0.8, "sigma_scale": 0.07},
        ),
        "dream_tuned_nano_flat_mimic": (
            "dream_tuned_nano_flat_mimic",
            {"amplification": 10, "base_decay": 0.2, "batch_size": 32, "iterations": 100,
             "recovery_rate": 0.0, "seed": 2026, "sensitivity": 0.4, "sigma_scale": 0.3},
        ),
        "dream_tuned_nano_mem0_eicu": (
            "dream_tuned_nano_mem0_eicu",
            {"amplification": 10, "base_decay": 0.8, "batch_size": 32, "iterations": 30,
             "recovery_rate": 0.0, "seed": 2026, "sensitivity": 0.4, "sigma_scale": 1.0},
        ),
        "dream_tuned_nano_mem0_mimic": (
            "dream_tuned_nano_mem0_mimic",
            {"amplification": 10, "base_decay": 0.8, "batch_size": 32, "iterations": 30,
             "recovery_rate": 0.0, "seed": 2026, "sensitivity": 0.4, "sigma_scale": 1.0},
        ),
        "dream_tuned_qwen_flat_eicu": (
            "dream_tuned_qwen_flat_eicu",
            {"amplification": 10, "base_decay": 0.8, "batch_size": 32, "iterations": 30,
             "recovery_rate": 0.0, "seed": 2026, "sensitivity": -0.8, "sigma_scale": 0.07},
        ),
        "dream_tuned_qwen_flat_mimic": (
            "dream_tuned_qwen_flat_mimic",
            {"amplification": 10, "base_decay": 0.2, "batch_size": 32, "iterations": 100,
             "recovery_rate": 0.0, "seed": 2026, "sensitivity": -0.4, "sigma_scale": 0.07},
        ),
    }
    registry = default_registry()
    for name, (instance_id, params) in expected.items():
        loaded = load_recovery_preset(ROOT / "configs", name)
        assert loaded == ComponentConfig("dream", False, params, instance_id)
        registry.check("recovery", loaded)
    config_path.write_text(config_path.read_text() + "\nrecovery: dream_tuned_nano_flat_eicu\n")
    loaded_exp = load_config(config_path)
    assert loaded_exp.components["recovery"] == ComponentConfig(
        "dream", False, expected["dream_tuned_nano_flat_eicu"][1], "dream_tuned_nano_flat_eicu"
    )


def test_duplicate_recovery_profile_is_rejected(tmp_path):
    recovery_dir = tmp_path / "recovery"
    recovery_dir.mkdir()
    (recovery_dir / "dream.yaml").write_text("name: dream\nprofiles:\n  dup_profile:\n    iterations: 5\n")
    (recovery_dir / "dup_profile.yaml").write_text("name: dream\nparams:\n  iterations: 5\n")
    with pytest.raises(ConfigurationError, match="Duplicate recovery profile"):
        load_recovery_preset(tmp_path, "dup_profile")
