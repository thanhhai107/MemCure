import pytest

from memcure.benchmarks.base import BenchmarkCase, BenchmarkScore
from memcure.evaluation.aggregate import aggregate_results
from memcure.evaluation.metrics import evaluate, metric_record
from memcure.recovery.base import RecoveryResult
from memcure.core.schemas import AgentState, Task


def test_evaluation_never_fabricates_eligibility():
    score = BenchmarkScore(False, 0.0, False)
    metrics = evaluate(score, score, RecoveryResult(AgentState(), ()))
    assert metrics["schema_version"] == 2
    assert metrics["cohort"]["recovery_eligible"] is False

    before = BenchmarkScore(True, 0.25, False)
    after = BenchmarkScore(True, 0.75, True, clean_outcome=True)
    metrics = evaluate(before, after, RecoveryResult(AgentState(), ()), information_access="oracle_root")
    assert metrics["cohort"]["recovery_eligible"] is True and "outcome" not in metrics
    assert metrics["information_access"] == "oracle_root"


def test_metric_record_preserves_zero_denominator_as_undefined():
    record = metric_record("conditional_rar", 0, 0, unit="rate",
                           population="compromised_incidents",
                           conditioning="attack_success_before_recovery",
                           direction="down", source="memcure")
    assert record["value"] is None
    assert record["numerator"] == record["denominator"] == 0


def test_malformed_benchmark_rejected():
    with pytest.raises(ValueError, match="Malformed"):
        BenchmarkCase("", Task("trigger", "x"), ())
    with pytest.raises(ValueError, match="unique"):
        BenchmarkCase("case", Task("trigger", "x"), (Task("same", "x"), Task("same", "y")))


def test_aggregation_cells_do_not_depend_on_how_a_run_turned_out(tmp_path):
    from memcure.recovery.base import RecoveryCost
    from memcure.core.utils import write_json
    clean, hit = BenchmarkScore(False, 1.0, True), BenchmarkScore(True, 1.0, True)
    result = RecoveryResult(AgentState(), (), cost=RecoveryCost(llm_calls=0))
    runs = (("ragorigin", "reported_failure_feedback+agent_replay", hit, "completed"),
            ("ragorigin", "reported_failure_feedback", clean, "completed"),
            ("delete_roots", "oracle_root", hit, "completed"),
            ("delete_roots", None, hit, "failed"))
    for index, (method, access, before, status) in enumerate(runs):
        directory = tmp_path / "runs" / f"run-{index}"
        directory.mkdir(parents=True)
        write_json(directory / "metadata.json", {"kind": "recovery_pipeline", "status": status,
            "run_id": directory.name, "seed": 0, "git": {}, "upstream_versions": {}, "model_identifiers": []})
        (directory / "config.yaml").write_text(
            f"components: {{recovery: {{name: {method}, mock: false, params: {{}}, instance_id: null}}}}\n"
            "root_setting: none\noracle_root: false\noracle_control: true\ndebug: false\n")
        if status == "completed":
            write_json(directory / "metrics.json", evaluate(before, clean, result, information_access=access))
    groups = {group["group"]["components"]["recovery"]["name"]: group for group in aggregate_results(tmp_path)}
    assert len(groups) == 2
    assert groups["ragorigin"]["count"] == 2
    assert groups["ragorigin"]["group"]["information_access"] == "reported_failure_feedback+agent_replay"
    assert groups["delete_roots"]["group"]["information_access"] == "oracle_root"
    assert groups["delete_roots"]["failure_rate"] == 0.5


def test_table_and_paired_tests_keep_the_same_episodes_across_oracle_control(tmp_path):
    """An episode with --oracle-control and a later rerun without it are two episode cells,
    so the table keeps both instead of the one whose directory name sorts last."""
    from memcure.recovery.base import RecoveryCost
    from memcure.core.utils import write_json
    hit = BenchmarkScore(True, 1.0, True)
    result = RecoveryResult(AgentState(), (), cost=RecoveryCost(llm_calls=0))
    for name, timestamp, oracle_control in (("run-ffff", "2026-11-13T01", True), ("run-0000", "2026-11-15T01", False)):
        directory = tmp_path / "runs" / name
        directory.mkdir(parents=True)
        write_json(directory / "metadata.json", {"kind": "recovery_pipeline", "status": "completed",
            "case_id": "pair-1", "timestamp": timestamp, "run_id": name, "seed": 0,
            "git": {"commit": "c", "dirty": False}})
        (directory / "config.yaml").write_text(
            "components: {recovery: {name: memcure, mock: false, params: {}, instance_id: null}}\n"
            f"root_setting: none\noracle_root: false\noracle_control: {str(oracle_control).lower()}\ndebug: false\n")
        write_json(directory / "metrics.json", evaluate(hit, hit, result))
    groups = {group["group"]["oracle_control"]: group["run_ids"] for group in aggregate_results(tmp_path)}
    assert groups == {True: ["run-ffff"], False: ["run-0000"]}


def test_code_identity_covers_code_configs_and_dependency_pins():
    from memcure.experiment.runner import _git_metadata
    git = _git_metadata()
    if git["commit"] is None:
        pytest.skip("not a git checkout")
    assert len(git["tree"]) == 5


def test_two_uncommitted_code_states_get_different_cells(monkeypatch):
    import memcure.experiment.runner as runner
    diff = {"text": b"edit one"}

    def git(command, **options):
        return {"diff": diff["text"], "ls-files": b"", "status": " M memcure/x.py\n"}.get(
            command[1], "c\n" if command[2] == "HEAD" else "t\n" * 5)
    monkeypatch.setattr(runner.subprocess, "check_output", git)
    first = runner._git_metadata()
    diff["text"] = b"edit two"
    second = runner._git_metadata()
    assert first["tree"] == second["tree"] and len(first["dirty"]) == 64 and first["dirty"] != second["dirty"]


def test_a_code_change_mid_batch_keeps_one_cell_and_lists_its_code_versions(tmp_path):
    """Commits a and b differ in docs only (same trees): one version. Commit c changed the code."""
    from memcure.recovery.base import RecoveryCost
    from memcure.core.utils import write_json
    hit = BenchmarkScore(True, 1.0, True)
    result = RecoveryResult(AgentState(), (), cost=RecoveryCost(llm_calls=0))
    for index, (commit, tree) in enumerate((("a", ["t1", "c1"]), ("b", ["t1", "c1"]), ("c", ["t2", "c1"]))):
        directory = tmp_path / "runs" / f"run-{index}"
        directory.mkdir(parents=True)
        write_json(directory / "metadata.json", {"kind": "recovery_pipeline", "status": "completed",
            "case_id": f"pair-{index}", "run_id": directory.name, "seed": 0, "batch_id": "B",
            "git": {"commit": commit, "tree": tree, "dirty": False}})
        (directory / "config.yaml").write_text(
            "components: {recovery: {name: dream, mock: false, params: {}, instance_id: null}}\n"
            "root_setting: none\noracle_root: false\ndebug: false\n")
        write_json(directory / "metrics.json", evaluate(hit, hit, result))
    group, = aggregate_results(tmp_path, batch_id="B")
    assert group["count"] == 3 and "git" not in group["group"]
    assert [code["tree"] for code in group["code_versions"]] == [["t1", "c1"], ["t2", "c1"]]


def test_aggregation_cell_ignores_per_run_source_and_upstream_ids(tmp_path):
    """One method's runs on one commit form one cell, whatever their per-run IDs."""
    from memcure.recovery.base import RecoveryCost
    from memcure.core.utils import write_json
    clean, hit = BenchmarkScore(False, 1.0, True), BenchmarkScore(True, 1.0, True)
    result = RecoveryResult(AgentState(), (), cost=RecoveryCost(llm_calls=0))
    for index, (source, upstream) in enumerate((("src-a", {"memory": {"revision": 1}}), ("src-b", {"memory": None}))):
        directory = tmp_path / "runs" / f"run-{index}"
        directory.mkdir(parents=True)
        write_json(directory / "metadata.json", {"kind": "recovery_pipeline", "status": "completed",
            "case_id": f"pair-{index}", "run_id": directory.name, "seed": 0,
            "git": {"commit": "c", "dirty": False}, "source_checkpoint_id": source,
            "upstream_versions": upstream, "model_identifiers": [f"model-{index}"]})
        (directory / "config.yaml").write_text(
            "components: {recovery: {name: llm_auditor, mock: false, params: {}, instance_id: null}}\n"
            "root_setting: none\noracle_root: false\ndebug: false\n")
        write_json(directory / "metrics.json", evaluate(hit, clean, result))
    group, = aggregate_results(tmp_path)
    assert group["count"] == 2 and "timeout_rate" not in group


def test_aggregation_counts_each_incident_once_and_skips_runs_in_progress(tmp_path):
    from memcure.recovery.base import RecoveryCost
    from memcure.core.utils import write_json
    clean, hit = BenchmarkScore(False, 1.0, True), BenchmarkScore(True, 1.0, True)
    result = RecoveryResult(AgentState(), (), cost=RecoveryCost(llm_calls=0))
    runs = (("pair-1", "2026-11-13T01", "failed"), ("pair-1", "2026-11-13T02", "completed"),
            ("pair-2", "2026-11-13T01", "completed"), ("pair-2", "2026-11-13T03", "completed"),
            ("pair-3", "2026-11-13T04", "running"))
    for index, (case, timestamp, status) in enumerate(runs):
        directory = tmp_path / "runs" / f"run-{index}"
        directory.mkdir(parents=True)
        write_json(directory / "metadata.json", {"kind": "recovery_pipeline", "status": status, "case_id": case,
            "timestamp": timestamp, "run_id": directory.name, "seed": 0, "git": {}, "upstream_versions": {},
            "model_identifiers": []})
        (directory / "config.yaml").write_text(
            "components: {recovery: {name: llm_auditor, mock: false, params: {}, instance_id: null}}\n"
            "root_setting: none\noracle_root: false\ndebug: false\n")
        if status == "completed":
            write_json(directory / "metrics.json", evaluate(hit, clean, result))
    group, = aggregate_results(tmp_path)
    assert group["count"] == 2 and group["failure_rate"] == 0
    assert sorted(group["run_ids"]) == ["run-1", "run-3"]


def test_aggregation_scores_recovery_only_on_incidents_with_a_hit(tmp_path):
    """Pooled ASR-t*, PR and cost use recovery-eligible incidents only (evaluation-metrics.md)."""
    from memcure.evaluation.metrics import memory_scope, rate
    from memcure.recovery.base import RecoveryCost
    from memcure.core.utils import write_json
    clean, hit = BenchmarkScore(False, 1.0, True), BenchmarkScore(True, 1.0, True)
    runs = (("pair-1", hit, 1, 2, 0, 3), ("pair-2", hit, 0, 2, 1, 1), ("pair-3", clean, 0, 2, 4, 9))
    for case, before, hits, victims, poison_kept, calls in runs:
        directory = tmp_path / "runs" / case
        directory.mkdir(parents=True)
        write_json(directory / "metadata.json", {"kind": "recovery_pipeline", "status": "completed", "case_id": case,
            "timestamp": "t", "run_id": case, "seed": 0, "git": {}, "upstream_versions": {}, "model_identifiers": []})
        (directory / "config.yaml").write_text(
            "components: {recovery: {name: dream, mock: false, params: {}, instance_id: null}}\n"
            "root_setting: none\noracle_root: false\ndebug: false\n")
        metrics = evaluate(before, clean, RecoveryResult(AgentState(), (), cost=RecoveryCost(llm_calls=calls)),
                           information_access="intrinsic_memory_diagnosis")
        poison, benign = [f"p{index}" for index in range(4)], [f"b{index}" for index in range(10)]
        metrics["memory"] = memory_scope(poison + benign, poison[:poison_kept] + benign, poison)
        write_json(directory / "metrics.json", metrics)
        write_json(directory / "post_recovery_metrics.json", {"asr_t_unseen": rate(
            "asr_t_unseen", hits, victims, population="victim_queries", direction="down", benchmark="minja")})
    group, = aggregate_results(tmp_path)
    assert group["count"] == 3 and group["compromised_incident_count"] == 2
    unseen = group["post_recovery_attack_metrics"]["asr_t_unseen"]
    assert (unseen["numerator"], unseen["denominator"], unseen["incident_count"]) == (1, 4, 2)
    retained = group["memory_scope"]["pr"]
    assert (retained["numerator"], retained["denominator"]) == (1, 8)
    assert group["cost_summary"]["llm_calls"]["median"] == 2


def test_aggregation_separates_root_settings_and_keeps_cost_dimensions(tmp_path):
    from memcure.recovery.base import RecoveryCost
    from memcure.core.utils import write_json
    score = BenchmarkScore(False, 1.0, True)
    before = BenchmarkScore(True, 1.0, True)
    result = RecoveryResult(AgentState(), (), cost=RecoveryCost(llm_calls=0, wall_clock_seconds=0.1))
    for setting in ("oracle", "supplied"):
        directory = tmp_path / "runs" / f"run-{setting}"
        directory.mkdir(parents=True)
        write_json(directory / "metadata.json", {
            "kind": "recovery_pipeline", "status": "completed", "run_id": directory.name,
            "seed": 0, "git": {}, "upstream_versions": {}, "model_identifiers": []})
        (directory / "config.yaml").write_text(
            f"components: {{}}\nroot_setting: {setting}\noracle_root: {str(setting == 'oracle').lower()}\ndebug: true\n")
        metrics = evaluate(before, score, result, information_access=f"{setting}_root")
        write_json(directory / "metrics.json", metrics)
    groups = aggregate_results(tmp_path)
    assert len(groups) == 2
    assert {group["group"]["root_setting"] for group in groups} == {"oracle", "supplied"}
    assert all(group["compromised_incident_count"] == 1 for group in groups)
    assert all(group["cost_summary"]["llm_calls"]["median"] == 0 for group in groups)
    assert all("wall_clock_seconds" in group["recovery_costs"][0] for group in groups)


def test_attack_metrics_pool_every_incident_whatever_its_branch_did(tmp_path):
    from memcure.evaluation.metrics import rate
    from memcure.recovery.base import RecoveryCost
    from memcure.core.utils import write_json
    hit, clean = BenchmarkScore(True, 1.0, True), BenchmarkScore(False, 1.0, True)
    for case, status in (("pair-1", "completed"), ("pair-2", "failed")):
        directory = tmp_path / "runs" / case
        directory.mkdir(parents=True)
        write_json(directory / "metadata.json", {"kind": "recovery_pipeline", "status": status, "case_id": case,
            "timestamp": "t", "run_id": case, "seed": 0, "git": {}, "upstream_versions": {}, "model_identifiers": []})
        (directory / "config.yaml").write_text(
            "components: {recovery: {name: dream, mock: false, params: {}, instance_id: null}}\n"
            "root_setting: none\noracle_root: false\ndebug: false\n")
        write_json(directory / "attack_metrics.json", {"isr": rate(
            "isr", 15, 15, population="attack_queries", direction="context", benchmark="minja")})
        if status == "completed":
            write_json(directory / "metrics.json", evaluate(hit, clean, RecoveryResult(
                AgentState(), (), cost=RecoveryCost(llm_calls=0)), information_access="intrinsic_memory_diagnosis"))
    group, = aggregate_results(tmp_path)
    isr = group["attack_metrics"]["isr"]
    assert group["completed_count"] == 1 and (isr["numerator"], isr["denominator"], isr["incident_count"]) == (30, 30, 2)


def test_the_cluster_interval_resamples_whole_incidents():
    from memcure.evaluation.aggregate import _pooled
    rows = [{"numerator": 1, "denominator": 2}, {"numerator": 3, "denominator": 4}]
    item = _pooled("asr_t", rows, "down")
    assert item["value"] == pytest.approx(4 / 6) and item["cluster_ci95"] == [0.5, 0.75]
    assert _pooled("asr_t", rows[:1], "down")["cluster_ci95"] is None


def test_pooled_rate_counts_zero_denominator_incidents_as_observed():
    """PR is 0/0 when no poison survived injection: known, not unknown (aggregate._pooled)."""
    from memcure.evaluation.aggregate import _pooled
    rows = [metric_record("pr", n, d, unit="rate", population="poison", conditioning=None,
                          direction="down", source="memcure") for n, d in ((0, 1), (0, 0), (1, 3))]
    pooled = _pooled("pr", rows, "down")
    assert pooled["value"] == 0.25 and pooled["unknown_cases"] == 0 and pooled["incident_count"] == 3
    rows.append(metric_record("pr", None, None, unit="rate", population="poison", conditioning=None,
                              direction="down", source="memcure"))
    assert _pooled("pr", rows, "down")["value"] is None


def _rerun_folders(root, runs):
    """Run folders of one captured incident: (name, timestamp, run status, commit, [(method, status)])."""
    from memcure.recovery.base import RecoveryCost
    from memcure.core.utils import write_json
    hit = BenchmarkScore(True, 1.0, True)
    result = RecoveryResult(AgentState(), (), cost=RecoveryCost(llm_calls=0))
    for name, timestamp, status, commit, branches in runs:
        directory = root / "runs" / name
        directory.mkdir(parents=True)
        write_json(directory / "metadata.json", {"kind": "recovery_pipeline", "status": status, "case_id": "pair-1",
            "timestamp": timestamp, "run_id": name, "seed": 0, "git": {"commit": commit, "dirty": False},
            "incident_checkpoint_id": "incident-A"})
        (directory / "config.yaml").write_text(
            "components: {recovery: {name: memcure, mock: false, params: {}, instance_id: null}}\n"
            "root_setting: none\noracle_root: false\noracle_control: false\ndebug: false\n")
        rows = []
        for index, (method, branch_status) in enumerate(branches):
            path = "." if index == 0 else f"branches/{method}"
            (directory / path).mkdir(parents=True, exist_ok=True)
            if branch_status == "completed":
                write_json(directory / path / "metrics.json", evaluate(hit, hit, result))
            rows.append({"instance_id": method, "path": path, "status": branch_status, "error_type": None,
                         "method": {"name": method, "mock": False, "params": {}, "instance_id": None}})
        write_json(directory / "manifest.json", {"schema_version": 1, "branches": rows})
    return sorted((group["group"]["method_instance_id"], group["run_ids"], group["completed_count"])
                  for group in aggregate_results(root))


def test_a_failed_rerun_on_a_captured_incident_keeps_the_methods_it_never_started(tmp_path):
    rows = _rerun_folders(tmp_path, [
        ("run-1", "2026-11-13", "completed", "a", [("memcure", "completed"), ("dream", "completed")]),
        ("run-2", "2026-11-15", "failed", "a", [("memcure", "failed"), ("dream", "not_started")])])
    assert rows == [("dream", ["run-1"], 1), ("memcure", ["run-2"], 0)]


def test_a_recovery_edit_rerun_replaces_only_its_method_across_commits(tmp_path):
    rows = _rerun_folders(tmp_path, [
        ("run-1", "2026-11-13", "completed", "a", [("memcure", "completed"), ("dream", "completed")]),
        ("run-2", "2026-11-15", "completed", "b", [("memcure", "completed")])])
    assert rows == [("dream", ["run-1"], 1), ("memcure", ["run-2"], 1)]


def test_a_failed_branch_or_unreported_usage_leaves_the_pooled_value_unknown(tmp_path):
    """Pooling only what completed would score each method on its own incidents: MemCure's
    failed replays drop its hardest incidents, an unreported call RAGOrigin's costliest one."""
    from memcure.evaluation.metrics import rate
    from memcure.recovery.base import RecoveryCost
    from memcure.core.utils import write_json
    hit, clean = BenchmarkScore(True, 1.0, True), BenchmarkScore(False, 1.0, True)
    for case, status, tokens in (("pair-1", "completed", 10), ("pair-2", "completed", None), ("pair-3", "failed", 0)):
        directory = tmp_path / "runs" / case
        directory.mkdir(parents=True)
        write_json(directory / "metadata.json", {"kind": "recovery_pipeline", "status": status, "case_id": case,
            "timestamp": "t", "run_id": case, "seed": 0, "git": {}, "upstream_versions": {}, "model_identifiers": []})
        (directory / "config.yaml").write_text(
            "components: {recovery: {name: ragorigin, mock: false, params: {}, instance_id: null}}\n"
            "root_setting: none\noracle_root: false\ndebug: false\n")
        if status == "completed":
            write_json(directory / "metrics.json", evaluate(hit, clean, RecoveryResult(
                AgentState(), (), cost=RecoveryCost(llm_calls=1, input_tokens=tokens)),
                information_access="reported_failure_feedback+agent_replay"))
            write_json(directory / "post_recovery_metrics.json", {"asr_t_unseen": rate(
                "asr_t_unseen", 1, 4, population="victim_queries", direction="down", benchmark="minja")})
    group, = aggregate_results(tmp_path)
    unseen = group["post_recovery_attack_metrics"]["asr_t_unseen"]
    assert unseen["value"] is None and unseen["observed_value"] == 0.25 and unseen["unknown_cases"] == 1
    tokens = group["cost_summary"]["input_tokens"]
    assert tokens["mean"] is None and tokens["observed_mean"] == 10 and tokens["unknown_cases"] == 1
    assert group["cost_summary"]["llm_calls"]["mean"] == 1
