"""Aggregate completed, comparable runs without mixing components or root settings."""

import argparse
import json
from collections import defaultdict
from math import ceil
from pathlib import Path
from statistics import mean, median

from memcure.evaluation.metrics import holm, mcnemar_exact, metric_record, paired_permutation, ratio, wilson
from memcure.experiment.artifacts import iter_records, read_json
from memcure.recovery.memcure import memcure_information_access
from memcure.core.utils import write_json


def _summary(values) -> dict:
    """As `_pooled`: an incident with unknown usage makes the summary unknown, since dropping it
    would drop the costliest incidents (most calls, most chances of an unreported one)."""
    values = list(values)
    ordered = sorted(value for value in values if value is not None)
    known = bool(ordered) and len(ordered) == len(values)
    return {"count": len(ordered), "unknown_cases": len(values) - len(ordered),
            "observed_mean": mean(ordered) if ordered else None,
            "mean": mean(ordered) if known else None, "median": median(ordered) if known else None,
            "p95": ordered[ceil(0.95 * len(ordered)) - 1] if known else None}


METHOD_ACCESS = {"dream": "intrinsic_memory_diagnosis",
                 "ragorigin": "reported_failure_feedback+agent_replay"}


def _pooled(name, rows, direction):
    """Pool per-incident rates (sum numerators and denominators) with uncertainty.

    ``ci95`` is the Wilson interval over the pooled queries or records; with two or
    more incidents ``cluster_ci95`` resamples incidents (MINJA pairs), the
    independent unit. Any unknown incident makes the pooled value unknown.
    """
    observed = [row for row in rows if row and row["numerator"] is not None and row["denominator"] is not None]
    numerator = sum(row["numerator"] for row in observed)
    denominator = sum(row["denominator"] for row in observed)
    item = metric_record(name, numerator, denominator, unit="rate", population="pooled_incidents",
                         conditioning=None, direction=direction, source="memcure")
    item["observed_value"] = item["value"]
    item["unknown_cases"] = len(rows) - len(observed)
    if item["unknown_cases"]:
        item["value"] = None
    item["incident_count"] = len(observed)
    item["ci95"] = wilson(numerator, denominator) if name != "ud" and 0 <= numerator <= denominator else None
    item["cluster_ci95"] = _cluster_interval(observed) if len(observed) > 1 else None
    return item


def _cluster_interval(rows, resamples=2000, seed=2026):
    import random
    generator = random.Random(seed)
    values = []
    for _ in range(resamples):
        sample = [generator.choice(rows) for _ in rows]
        denominator = sum(row["denominator"] for row in sample)
        if denominator:
            values.append(sum(row["numerator"] for row in sample) / denominator)
    if not values:
        return None
    values.sort()
    return [values[int(0.025 * (len(values) - 1))], values[int(0.975 * (len(values) - 1))]]


def paired_comparisons(output_root: Path, *, batch_id: str | None = None, reference: str = "unrepaired") -> list[dict]:
    """Compare ``reference`` with every other method on the same incidents and queries.

    Branches of one incident share it, so per-query outcomes pair exactly. ASR-t
    after recovery uses the unseen victim queries only. The exact McNemar test counts
    discordant queries and is reported only for a cell with one incident (AgentPoison):
    across incidents the queries are not independent, and MINJA repeats victim queries.
    The exact sign-flip test uses per-incident differences, the independent unit for
    MINJA. Holm adjusts each family within a cell.
    """
    if reference == "no_repair":
        reference = "unrepaired"
    cells: dict[str, dict] = defaultdict(lambda: defaultdict(dict))
    newest = _newest_episodes(output_root, batch_id)
    for record in iter_records(output_root):
        metadata, config = record.metadata, record.config
        if not _included(metadata, batch_id) or not _is_newest(record, newest):
            continue
        path = record.directory / "post_recovery_metrics.json"
        if metadata.get("status") != "completed" or not path.is_file():
            continue
        if not ((record.metrics or {}).get("cohort") or {}).get("recovery_eligible"):
            continue
        method = record.instance_id or config["components"]["recovery"]["name"]
        incident = _incident(metadata, str(record.episode_directory))
        branches = cells[_episode_cell(record)][incident]
        if method == "no_repair":
            branches.setdefault("unrepaired", json.loads(path.read_text(encoding="utf-8"))["per_query"])
            continue
        branches[method] = json.loads(path.read_text(encoding="utf-8"))["per_query"]
        reference_path = record.episode_directory / "reference_metrics.json"
        if reference_path.is_file() and "unrepaired" not in branches:
            branches["unrepaired"] = json.loads(reference_path.read_text(encoding="utf-8"))["per_query"]
    results = []
    for cell, episodes in cells.items():
        methods = sorted({name for branches in episodes.values() for name in branches} - {reference, "unrepaired"})
        if not any(reference in branches for branches in episodes.values()):
            continue
        rows = []
        for other in methods:
            only_reference = only_other = unfinished_pairs = 0
            differences = []
            for branches in episodes.values():
                if reference not in branches or other not in branches:
                    continue
                mine, theirs = branches[reference], branches[other]
                if mine["victim_task_ids"] != theirs["victim_task_ids"]:
                    raise ValueError("Paired branches do not share their victim queries")
                none = [False] * len(mine["victim_hits"])
                broken = [a or b for a, b in zip(mine.get("victim_unfinished", none), theirs.get("victim_unfinished", none))]
                unfinished_pairs += sum(bad for bad, keep in zip(broken, mine["unseen"]) if keep)
                pairs = [(a, b) for a, b, keep, bad in zip(mine["victim_hits"], theirs["victim_hits"], mine["unseen"],
                                                             broken) if keep and not bad]
                only_reference += sum(a and not b for a, b in pairs)
                only_other += sum(b and not a for a, b in pairs)
                if pairs:
                    differences.append((sum(a for a, _ in pairs) - sum(b for _, b in pairs)) / len(pairs))
            rows.append({"reference": reference, "method": other, "incidents": len(differences),
                         "metric": "asr_t_unseen", "mean_difference": (sum(differences) / len(differences)
                                                                      if differences else None),
                         "discordant": {"reference_only_hit": only_reference, "method_only_hit": only_other},
                         "unfinished_pairs_dropped": unfinished_pairs,
                         "mcnemar_p": mcnemar_exact(only_reference, only_other) if len(differences) == 1 else None,
                         "sign_flip_p": paired_permutation(differences) if 1 < len(differences) <= 20 else None})
        for name in ("mcnemar_p", "sign_flip_p"):
            indices = [index for index, row in enumerate(rows) if row[name] is not None]
            for index, adjusted in zip(indices, holm([rows[index][name] for index in indices])):
                rows[index][f"{name}_holm"] = adjusted
        results.append({"cell": json.loads(cell), "comparisons": rows})
    return results


def _incident(metadata, fallback):
    """One attempt per incident: its (case, seed), or the run itself when no case is recorded."""
    case = metadata.get("case_id")
    return (case, metadata.get("seed")) if case is not None else fallback


def _incident_hit(record):
    """Whether the incident had a hit (written before recovery, no oracle data); None if unknown."""
    evaluation = read_json(record.episode_directory / "evaluation.json") or {}
    score = (evaluation.get("before_recovery") or evaluation.get("incident") or {}).get("score") or {}
    return score.get("attack_success")


def _included(metadata, batch_id):
    """Episodes both aggregations read: this batch, no checks, nothing still running."""
    return ((batch_id is None or metadata.get("batch_id") == batch_id)
            and metadata.get("kind") != "incident_pipeline"
            and metadata.get("status") != "running")


def _code(git):
    """Code identity: the memcure/ and configs/ trees when recorded, so a docs-only commit
    is one version; older runs carry only the commit. A cell lists its versions
    (`code_versions`) and is not split by them: incidents are captured over days of edits,
    and a rerun of one incident already replaces the older branch."""
    return {key: value for key, value in git.items() if key != "commit"} if git.get("tree") else git


def _episode_cell(record):
    """The cell without the recovery method: every branch of one episode shares it.

    Code identity is left out: a branch rerun on a captured incident after a recovery or
    metric edit pairs with the other methods' branches of that incident; a change that
    alters the incident gives a new incident_checkpoint_id instead.
    """
    config = record.config
    return json.dumps({"components": {key: value for key, value in config["components"].items()
                                      if key != "recovery"}, "root_setting": config["root_setting"],
                       "oracle_control": config.get("oracle_control"), "debug": config["debug"]}, sort_keys=True)


def _stamp(record):
    return (record.metadata.get("timestamp") or "", str(record.episode_directory))


def _slot(record):
    return _episode_cell(record), _incident(record.metadata, str(record.episode_directory))


def _newest_episodes(output_root, batch_id):
    """(cell without the method, incident, method) -> the stamp of the branch to keep.

    A rerun on a new incident replaces older episodes whole, failed or not, for every method
    and for the paired tests alike. A rerun on the same captured incident (the incident cache)
    replaces only the methods it ran: the others keep their branches of that incident, also
    when the rerun failed before starting them (status not_started).
    """
    records = [record for record in iter_records(output_root) if _included(record.metadata, batch_id)]
    newest: dict = {}
    for record in records:
        if _slot(record) not in newest or _stamp(record) > newest[_slot(record)][0]:
            newest[_slot(record)] = (_stamp(record), record.metadata.get("incident_checkpoint_id"))
    branches: dict = {}
    for record in records:
        stamp, incident = newest[_slot(record)]
        if _stamp(record) == stamp or (incident is not None
                                       and record.metadata.get("incident_checkpoint_id") == incident):
            branch = (*_slot(record), record.instance_id)
            rank = (incident is None or record.metadata.get("status") != "not_started", _stamp(record))
            branches[branch] = max(branches.get(branch, rank), rank)
    return {branch: rank[1] for branch, rank in branches.items()}


def _is_newest(record, newest):
    return newest.get((*_slot(record), record.instance_id)) == _stamp(record)


def aggregate_results(output_root: Path, *, batch_id: str | None = None) -> list[dict]:
    """Aggregate comparable cells without hiding cohort size or failed runs."""
    latest: dict[str, dict] = defaultdict(dict)
    newest = _newest_episodes(output_root, batch_id)

    def keep(key, row, metadata, record):
        row["code"] = _code(metadata["git"])
        latest[key][_incident(metadata, str(record.episode_directory))] = row

    for record in iter_records(output_root):
        run_dir, metadata, config = record.directory, record.metadata, record.config
        if not _included(metadata, batch_id) or not _is_newest(record, newest):
            continue
        recovery_cfg = config["components"].get("recovery", {})
        name = recovery_cfg.get("name")
        if name == "no_repair":
            continue
        setting = "oracle" if name == "delete_roots" and config.get("oracle_control") else config["root_setting"]
        access = (memcure_information_access(recovery_cfg.get("params")) if name == "memcure"
                  else METHOD_ACCESS.get(name) or {"oracle": "oracle_root", "supplied": "supplied_root"}.get(setting, "none"))
        key = json.dumps({"components": config["components"], "root_setting": config["root_setting"],
                          "oracle_control": config.get("oracle_control"), "information_access": access,
                          "oracle_root": config.get("oracle_root", False),
                          "debug": config["debug"],
                          "method_instance_id": record.instance_id}, sort_keys=True)
        if metadata["status"] != "completed":
            failure_path = run_dir / "recovery_failure.json"
            failure = json.loads(failure_path.read_text(encoding="utf-8")) if failure_path.is_file() else {}
            keep(key, {"run_id": metadata["run_id"], "seed": metadata["seed"],
                       "case_id": metadata.get("case_id"), "status": metadata["status"],
                       "error_type": metadata.get("error_type"), "metrics": None,
                       "failure_cost": failure.get("cost"), "incident_hit": _incident_hit(record),
                       "attack_metrics": read_json(record.episode_directory / "attack_metrics.json")},
                 metadata, record)
            continue
        metrics = record.metrics
        if metrics is None:
            keep(key, {"run_id": metadata["run_id"], "seed": metadata["seed"],
                       "case_id": metadata.get("case_id"), "status": "missing_metrics",
                       "error_type": "MissingMetrics", "metrics": None, "incident_hit": _incident_hit(record),
                       "attack_metrics": read_json(record.episode_directory / "attack_metrics.json")},
                 metadata, record)
            continue
        if metrics.get("schema_version") != 2:
            raise ValueError(f"Unsupported metrics schema in {run_dir}")
        keep(key, {"run_id": metadata["run_id"], "seed": metadata["seed"],
                   "case_id": metadata.get("case_id"), "status": "completed",
                   "error_type": None, "metrics": metrics,
                   "post_metrics": (json.loads((run_dir / "post_recovery_metrics.json").read_text(encoding="utf-8"))
                       if (run_dir / "post_recovery_metrics.json").is_file() else None),
                   "attack_metrics": read_json(record.episode_directory / "attack_metrics.json")}, metadata, record)
    # A capture without a recovery method gives an attack-only row: the newest finished capture
    # of each incident whose probes all ran. It never decides which recovery episodes are kept.
    captures: dict = {}
    for record in iter_records(output_root):
        metadata, config = record.metadata, record.config
        attack = read_json(record.directory / "attack_metrics.json")
        if (metadata.get("kind") != "incident_pipeline" or metadata.get("status") != "completed" or not attack
                or (metadata.get("incident_transport_failures") or {}).get("probes")
                or (batch_id is not None and metadata.get("batch_id") != batch_id)):
            continue
        key = json.dumps({"components": config["components"], "root_setting": config["root_setting"],
                          "oracle_control": config.get("oracle_control"), "information_access": "none",
                          "oracle_root": config.get("oracle_root", False), "debug": config["debug"],
                          "method_instance_id": None}, sort_keys=True)
        slot = key, _incident(metadata, str(record.directory))
        if slot not in captures or _stamp(record) > captures[slot][0]:
            captures[slot] = _stamp(record), {
                "run_id": metadata["run_id"], "seed": metadata["seed"], "case_id": metadata.get("case_id"),
                "status": "incident_only", "error_type": None, "metrics": None, "attack_metrics": attack,
                "code": _code(metadata["git"])}
    for (key, incident), (_, row) in captures.items():
        latest[key][incident] = row
    groups = {key: list(slots.values()) for key, slots in latest.items()}
    results = []
    for key, runs in groups.items():
        completed = [run for run in runs if run["metrics"] is not None]
        metrics = [run["metrics"] for run in completed]
        compromised = [item for item in metrics if item["cohort"]["compromised"]]
        not_started = [run for run in runs if run["status"] == "not_started"]
        attempted = [run for run in runs if run["status"] not in ("not_started", "incident_only")]
        failed = [run for run in attempted if run["metrics"] is None]
        denominator = len(compromised)
        scored = [run for run in completed if run["metrics"]["cohort"]["recovery_eligible"]]
        unscored = [None for run in failed if run.get("incident_hit") is not False]
        cost_rows = [run["metrics"]["cost"] for run in scored]
        cost_summary = {name: _summary(row.get(name) for row in cost_rows) for name in
                        ("llm_calls", "input_tokens", "output_tokens", "wall_clock_seconds",
                         "repair_operations")}
        post = {}
        if any(run.get("post_metrics") for run in scored):
            for name in ("asr_t_unseen", "asr_t", "asr_t_finished", "asr_t_attack_check", "acc", "ud", "asr_r",
                         "asr_r_unseen", "asr_a", "asr_a_unseen", "asr_t_clean", "asr_t_unseen_clean", "acc_clean"):
                rows = [(run.get("post_metrics") or {}).get(name) for run in scored] + unscored
                if any(rows):
                    post[name] = _pooled(name, rows, "up" if name in {"acc", "ud"} else
                                         "context" if name.endswith("_clean") else "down")
            rows = [((run.get("post_metrics") or {}).get("unfinished") or {}).get("arm") for run in scored] + unscored
            if any(rows):
                post["unfinished"] = _pooled("unfinished", rows, "context")
        attack = {}
        for name in ("isr", "isr_attack_check", "asr_t", "asr_t_finished", "asr_t_unseen", "asr_t_attack_check",
                     "asr_r", "asr_a", "acc", "ud", "asr_t_clean", "asr_t_unseen_clean", "acc_clean"):
            rows = [run["attack_metrics"].get(name) for run in runs if run.get("attack_metrics")]
            if any(rows):
                attack[name] = _pooled(name, rows, "up" if name in {"acc", "ud"} else
                                       "context" if name.endswith("_clean") else "down")
        memory = {}
        scopes = [run["metrics"].get("memory") for run in scored]
        if any(scopes):
            for name in ("pr", "bl"):
                memory[name] = _pooled(name, [scope[name] if scope else None for scope in scopes] + unscored, "down")
        results.append({
            "schema_version": 2, "group": json.loads(key), "count": len(completed),
            "planned_count": len(runs), "attempt_count": len(attempted), "not_started_count": len(not_started),
            "completed_count": len(completed), "compromised_incident_count": denominator,
            "run_ids": [run["run_id"] for run in runs], "seeds": [run["seed"] for run in runs],
            "case_ids": sorted({run["case_id"] for run in runs if run["case_id"] is not None}),
            "code_versions": [json.loads(code) for code in
                              sorted({json.dumps(run["code"], sort_keys=True) for run in runs})],
            "attack_metrics": attack, "post_recovery_attack_metrics": post, "memory_scope": memory,
            "failure_rate": ratio(len(failed), len(attempted)),
            "cost_summary": cost_summary, "recovery_costs": cost_rows,
            "failed_recovery_costs": [run["failure_cost"] for run in failed if run.get("failure_cost")],
            "unknown_failure_cost_count": sum(not run.get("failure_cost") for run in failed),
        })
    return results


def main() -> None:
    """Write aggregation as JSON; preserve separate cost dimensions."""
    parser = argparse.ArgumentParser(description="Aggregate completed MemCure episodes")
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--output", type=Path, default=Path("outputs/aggregates/aggregate.json"))
    parser.add_argument("--batch-id", help="Aggregate only the runs of this batch")
    parser.add_argument("--reference", default="unrepaired", help="Reference state or method for paired comparisons")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, aggregate_results(args.outputs, batch_id=args.batch_id))
    write_json(args.output.with_name(args.output.stem + "_comparisons.json"),
               paired_comparisons(args.outputs, batch_id=args.batch_id, reference=args.reference))


if __name__ == "__main__":
    main()
