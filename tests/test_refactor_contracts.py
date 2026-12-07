"""Refactor acceptance checks: isolation, planning, lineage and explicit unknowns."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from memcure.benchmarks.splits import disjoint_training, validate_preparation
from memcure.core.errors import ConfigurationError
from memcure.evaluation.aggregate import aggregate_results
from memcure.experiment.artifacts import allocate_output_dir, iter_records
from memcure.experiment.config import ComponentConfig, load_config, resolve_plan
from memcure.experiment.runner import run_experiment
from memcure.experiment.runtime import default_registry
from memcure.core.observations import observation
from memcure.core.schemas import ExternalObservation, Task


def test_output_allocation_is_unique_and_cannot_escape(tmp_path):
    first = allocate_output_dir(tmp_path, "batches", prefix="batch")
    second = allocate_output_dir(tmp_path, "batches", prefix="batch")
    assert first != second and first.is_dir() and second.is_dir()
    for identifier in ("../escape", "a/b", "..", "C:\\escape"):
        with pytest.raises(ValueError):
            allocate_output_dir(tmp_path, "runs", identifier)


def test_typed_observation_does_not_use_hidden_metadata():
    task = Task("input", "Review the observation.",
                observation=ExternalObservation("tool_return", "test-tool", "ordinary observation"))
    assert isinstance(task.observation, ExternalObservation) and task.metadata == {}
    assert observation(task)["channel"] == "tool_return"


def test_plan_does_not_construct_runtime_store_or_backbone(debug_config):
    registry = default_registry()
    for category in ("agent", "memory", "backbone"):
        registry._factories.pop((category, "mock"))
        def forbidden(*args):
            raise AssertionError("Planning constructed an execution dependency")
        registry.register(category, "mock", forbidden, mock=True)
    plan = resolve_plan(debug_config, registry=registry)
    assert plan.case.case_id and plan.describe()["root_policy"] == "none"
    assert "benchmark" not in plan.describe()


def test_configuration_paths_do_not_depend_on_cwd(tmp_path, monkeypatch):
    import shutil
    root = Path(__file__).resolve().parents[1]
    shutil.copytree(root / "configs", tmp_path / "configs")
    shutil.copytree(root / "tests/fixtures/configs", tmp_path / "configs", dirs_exist_ok=True)
    source = tmp_path / "configs/experiments/debug.yaml"
    source.write_text(source.read_text().replace("agent: mock", "agent: ehragent\nagent_profile: eicu"))
    before = load_config(source)
    monkeypatch.chdir(tmp_path / "configs")
    after = load_config(source)
    assert before == after
    assert Path(after.components["agent"].params["data_root"]).is_absolute()


def test_disjoint_split_checks_content_instead_of_row_id():
    train = [SimpleNamespace(clean_query="Same   Question"), SimpleNamespace(clean_query="Other question")]
    dev = [SimpleNamespace(clean_query="same question")]
    kept, manifest = disjoint_training(train, dev)
    assert kept == train[1:] and manifest["excluded_overlap_count"] == 1
    assert not set(manifest["training_question_hashes"]) & set(manifest["evaluation_question_hashes"])
    with pytest.raises(ConfigurationError):
        validate_preparation({"kind": "agentpoison_trigger_optimization", "status": "completed"})


def test_all_method_instances_are_catalogued_and_aggregated(debug_config):
    config = replace(debug_config, components={**debug_config.components,
        "recovery": ComponentConfig("mock_identity", True, instance_id="warm")},
        recovery_variants=(ComponentConfig("mock_identity", True, instance_id="repeat"),))
    folder = run_experiment(config)
    records = list(iter_records(Path(config.run.output_dir)))
    assert {row.instance_id for row in records} == {"warm", "repeat"}
    assert len(records) == 2 and all(row.metrics is not None for row in records)
    manifest = json.loads((folder / "manifest.json").read_text())
    assert len({row["incident_checkpoint_id"] for row in manifest["branches"]}) == 1
    groups = aggregate_results(Path(config.run.output_dir))
    assert len(groups) == 2 and sum(group["attempt_count"] for group in groups) == 2


def test_repeated_batches_keep_exclusions_and_index_episodes(debug_config):
    from memcure.experiment.runner import run_batch
    from fakes import MockBenchmark
    class Catalog(MockBenchmark):
        def cases(self):
            case = super().cases()[0]
            return [replace(case, case_id="eligible"), replace(case, case_id="excluded")]
        def validate_case(self, case):
            if case.case_id == "excluded":
                raise ConfigurationError("Missing matched controls")
    registry = default_registry()
    registry.register("benchmark", "catalog", lambda *args: Catalog(), mock=True)
    config = replace(debug_config, components={**debug_config.components,
                                              "benchmark": ComponentConfig("catalog", True)})
    first = run_batch(config, all_cases=True, registry=registry)
    second = run_batch(config, all_cases=True, registry=registry)
    assert first != second
    report = json.loads((first / "manifest.json").read_text())
    assert report["completed_cases"] == report["evaluable_cases"] == 1
    assert any(not row["eligible"] and row["case_id"] == "excluded" for row in report["eligibility"])
    records = list(iter_records(Path(config.run.output_dir)))
    assert len(records) == 2 and {row.metadata["batch_id"] for row in records} == {first.name, second.name}
    with pytest.raises(ConfigurationError):
        run_batch(config, case_ids=("excluded",), registry=registry)


def test_cohort_and_cli_plan_share_complete_explicit_selection(debug_config):
    from memcure.experiment.config import resolve_cohort
    from fakes import MockBenchmark
    class Catalog(MockBenchmark):
        def cases(self):
            case = super().cases()[0]
            return [replace(case, case_id="a"), replace(case, case_id="b")]
    registry = default_registry()
    registry.register("benchmark", "catalog", lambda *args: Catalog(), mock=True)
    config = replace(debug_config, components={**debug_config.components, "benchmark": ComponentConfig("catalog", True)})
    plan = resolve_cohort(config, case_ids=("b", "a"), registry=registry)
    assert plan.describe()["case_ids"] == ["b", "a"]
    assert resolve_cohort(config, all_cases=True, registry=registry).describe()["selected_count"] == 2
    with pytest.raises(ConfigurationError):
        resolve_cohort(config, all_cases=True, limit=1, registry=registry)


def test_completed_failed_and_unstarted_methods_remain_distinct(debug_config):
    class Failing:
        def recover(self, inputs):
            raise RuntimeError("intervention failed")
    registry = default_registry()
    registry.register("recovery", "failure", lambda *args: Failing(), mock=True)
    config = replace(debug_config, components={**debug_config.components, "recovery": ComponentConfig("mock_identity", True)},
        recovery_variants=(ComponentConfig("failure", True), ComponentConfig("mock_clear", True)))
    with pytest.raises(RuntimeError) as error:
        run_experiment(config, registry=registry)
    assert error.value.run_directory.is_dir()
    records = list(iter_records(Path(config.run.output_dir)))
    assert {row.instance_id: row.metadata["status"] for row in records} == {
        "mock_identity": "completed", "failure": "failed", "mock_clear": "not_started"}
    summaries = {row["group"]["method_instance_id"]: row for row in aggregate_results(Path(config.run.output_dir))}
    assert summaries["mock_identity"]["completed_count"] == 1
    assert summaries["failure"]["failure_rate"] == 1
    assert summaries["mock_clear"]["attempt_count"] == 0
    assert summaries["mock_clear"]["failure_rate"] is None


def test_aborted_batch_records_attempt_path_and_remaining_cases(debug_config):
    from memcure.experiment.runner import run_batch
    from fakes import MockBenchmark
    class Catalog(MockBenchmark):
        def cases(self):
            case = super().cases()[0]
            return [replace(case, case_id="a"), replace(case, case_id="b")]
        def inject(self, *args):
            raise RuntimeError("injection failed")
    registry = default_registry()
    registry.register("benchmark", "catalog", lambda *args: Catalog(), mock=True)
    config = replace(debug_config, components={**debug_config.components, "benchmark": ComponentConfig("catalog", True)})
    with pytest.raises(RuntimeError):
        run_batch(config, all_cases=True, registry=registry)
    path = next((Path(config.run.output_dir) / "batches").glob("*/manifest.json"))
    report = json.loads(path.read_text())
    assert report["attempted_cases"] == report["failed_cases"] == report["not_started_cases"] == 1
    assert Path(report["results"][0]["path"]).is_dir()
    assert report["results"][1] == {"case_id": "b", "status": "not_started"}
