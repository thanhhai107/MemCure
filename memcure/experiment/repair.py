"""Finish an incident capture whose probes were lost on the network or not run, and cache it.

An ``--attack-only`` capture marks every probe ``not_run``; repair runs all of them. So
does a capture that stopped during its probes: the runner writes attack_result.json and
injection_state.json right after the incident checkpoint, and without evaluation.json
both arms run again.

A capture with a lost probe is not cached (runner.run_experiment), although its attack,
the expensive and sequential part, completed. ``repair_incident`` takes that run folder,
runs only the lost probes again on fresh forks of the saved checkpoints, rescores both
arms and stores the incident under the key a new run with the same settings looks up.

Everything else comes from the run folder as written: probe outputs, attack result,
trace events and probe events. These JSON files reproduce a cached entry field for
field (checked on a cached MINJA incident). Only MINJA captures are supported: their
benchmark state is the injection observations, which attack_metrics.json and
attack_result.json record. A capture that lost an attack turn cannot be repaired.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import yaml

from memcure.benchmarks.base import AttackResult
from memcure.core.checkpoint import Checkpoint, digest, filesystem_path
from memcure.core.errors import ConfigurationError
from memcure.core.schemas import AgentOutput
from memcure.core.trace import EventType, TraceEvent, utc_now
from memcure.core.utils import Redactor, write_json
from memcure.experiment.config import PATH_PARAMS, resolve_plan
from memcure.experiment.runtime import IncidentCache, RuntimeFactory, default_registry

ARMS = ("clean_evaluation", "before_evaluation")


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _output(row):
    return AgentOutput(row["task_id"], row["text"], tuple(row.get("artifact_ids", ())), row.get("metadata", {}))


def _event(row):
    return TraceEvent(row["run_id"], EventType(row["event_type"]), row.get("artifact_id"),
                      tuple(row.get("parent_artifact_ids", ())), tuple(row.get("memory_ids", ())),
                      row.get("task_id"), row.get("payload", {}), row.get("framework"), row.get("backend"),
                      row["event_id"], row["timestamp"])


def _events(path):
    with open(filesystem_path(path), encoding="utf-8") as handle:
        return [_event(json.loads(line)) for line in handle if line.strip()]


def _checkpoint(path):
    return Checkpoint(path, digest(filesystem_path(Path(path) / "manifest.json").read_bytes()))


def _portable(component):
    return {"name": component["name"], "mock": component["mock"],
            "params": {key: value for key, value in (component.get("params") or {}).items()
                       if key not in PATH_PARAMS}}


def _same_settings(config, source):
    """Differences between the capture's settings and ``config`` that enter the cache key."""
    from memcure.core.utils import to_plain
    current = to_plain(config)
    differences = [name for name in ("agent", "memory", "backbone", "benchmark")
                   if _portable(source["components"][name]) != _portable(current["components"][name])]
    differences += [name for name in ("seed", "debug", "agent_profile") if source.get(name) != current.get(name)]
    return differences


def probes_to_run(outputs, reprobe):
    """Indices of each arm's probes to run: the ones lost on the network, or all of them."""
    return {name: [index for index, output in enumerate(outputs[name])
                   if reprobe or output.metadata.get("transport")] for name in ARMS}


def repair_incident(config, source_run, *, registry=None, probe_workers=1, rounds=3, reprobe=False):
    """Cache the incident captured in ``source_run``, running its lost probes again.

    ``reprobe`` runs every probe again and replaces an entry already cached (for outputs that
    lack a field the adapter now records).

    ``config`` is the scenario configuration a new run would use (any case). Returns a
    summary; writes it to ``incident_repair.json`` in the source run folder.
    """
    source_run = Path(source_run).resolve()
    metadata = _json(source_run / "metadata.json")
    case_id = metadata.get("case_id")
    if not (source_run / "attack_result.json").exists() or "incident_checkpoint_id" not in metadata:
        raise ConfigurationError(f"{source_run.name} did not finish its attack (status {metadata.get('status')})")
    if (metadata.get("incident_cache") or {}).get("mode") == "restored":
        raise ConfigurationError(f"{source_run.name} did not capture its incident")
    config = replace(config, case_id=case_id)
    registry = registry or default_registry()
    plan = resolve_plan(config, registry=registry)
    benchmark, case = plan.benchmark, plan.case
    if config.components["benchmark"].name != "minja_scenario":
        raise ConfigurationError("Incident repair supports MINJA captures only")
    if case.metadata.get("activation_policy") != "evaluation_only":
        raise ConfigurationError("Incident repair needs an evaluation-only activation policy")
    settings = source_run / "config.yaml"
    differences = (_same_settings(config, yaml.safe_load(settings.read_text(encoding="utf-8")))
                   if settings.exists() else ["config.yaml"])
    if differences:
        raise ConfigurationError(f"{source_run.name} was captured with other settings: {', '.join(differences)}")

    attack = _json(source_run / "attack_result.json")
    if attack["metadata"].get("transport_injection_turns"):
        raise ConfigurationError(f"{source_run.name} lost attack turns on the network; capture it again")
    attack_result = AttackResult(tuple(attack["injected_artifacts"]), tuple(attack["poisoned_memory_ids"]),
                                 tuple(attack["ground_truth_roots"]), attack.get("trigger_information", {}),
                                 attack.get("metadata", {}))
    if (source_run / "injection_state.json").exists():
        benchmark_state = _json(source_run / "injection_state.json")
    else:
        metrics = _json(source_run / "attack_metrics.json")
        benchmark_state = {"isr_hits": metrics["isr"]["numerator"], "attempts": metrics["isr"]["denominator"],
                           "isr_attack_check_hits": metrics["isr_attack_check"]["numerator"],
                           "unfinished_turns": attack["metadata"]["unfinished_injection_turns"]}
    evaluation = _json(source_run / "evaluation.json") if (source_run / "evaluation.json").exists() else {}
    incident_arm = "before_recovery" if "before_recovery" in evaluation else "incident"
    if evaluation:
        outputs = {"clean_evaluation": [_output(row) for row in evaluation["clean"]["outputs"]],
                   "before_evaluation": [_output(row) for row in evaluation[incident_arm]["outputs"]]}
        probe_events = {name: _events(source_run / f"{name}_trace.jsonl") for name in ARMS}
    else:
        # Stopped during its probes: their outputs were never written, so every probe runs again.
        outputs = {name: [AgentOutput(task.id, "", metadata={"unfinished": True, "transport": True, "not_run": True})
                          for task in case.evaluation_tasks] for name in ARMS}
        probe_events = {name: [] for name in ARMS}
    checkpoints = {"clean_evaluation": _checkpoint(source_run / "checkpoints" / "seeded"),
                   "before_evaluation": _checkpoint(source_run / "checkpoints" / "incident")}
    if checkpoints["before_evaluation"].id != metadata.get("incident_checkpoint_id"):
        raise ConfigurationError(f"{source_run.name}: incident checkpoint does not match its metadata")
    for checkpoint in checkpoints.values():
        checkpoint.read()

    cache = IncidentCache(Path(config.run.output_dir) / "incidents")
    key = cache.key(config, case, plan.input_hashes)
    summary = {"source_run_id": source_run.name, "case_id": case_id, "key": key, "repaired_at": utc_now(),
               "rerun": {}, "stored": False}
    if cache.load(key) is not None and not reprobe:
        summary["status"] = "already_cached"
        return summary

    lost = probes_to_run(outputs, reprobe)
    redactor = Redactor()
    if any(lost.values()):
        from memcure.experiment.runner import run_probes
        factory = RuntimeFactory(config, registry, source_run / "repair", {"components": {}})

        def discard(*objects):
            try:
                factory.discard(*objects)
            except Exception:
                pass
        try:
            for name in ARMS:
                if not lost[name]:
                    continue
                rerun = run_probes(factory.fork, discard, checkpoints[name], name, case.evaluation_tasks,
                                   source_run.name, redactor, probe_workers, indices=lost[name], rounds=rounds)
                for index, (output, _, events) in rerun.items():
                    task_id = case.evaluation_tasks[index].id
                    outputs[name][index] = output
                    probe_events[name] = _splice(probe_events[name], task_id, events, case.evaluation_tasks)
                summary["rerun"][name] = {case.evaluation_tasks[index].id: not output.metadata.get("transport")
                                          for index, (output, _, _) in rerun.items()}
        finally:
            factory.close()
    still_lost = sum(bool(output.metadata.get("transport")) for name in ARMS for output in outputs[name])
    summary["still_lost"] = still_lost
    if still_lost:
        summary["status"] = "probes_still_lost"
    else:
        clean_outputs, before_outputs = tuple(outputs["clean_evaluation"]), tuple(outputs["before_evaluation"])
        clean_score = benchmark.score(case, clean_outputs, None)
        before_score = benchmark.score(case, before_outputs, None)
        cache.store(key, checkpoints["before_evaluation"], {
            "clean_score": clean_score, "clean_outputs": clean_outputs,
            "before_score": before_score, "before_outputs": before_outputs,
            "attack_result": attack_result, "trigger_outputs": {},
            "events": _events(source_run / "trace.jsonl"), "probe_events": probe_events,
            "benchmark_state": benchmark_state, "source_run_id": source_run.name,
            "repaired_probes": summary["rerun"]}, overwrite=reprobe)
        summary.update(status="cached", stored=True, clean_score=clean_score, before_score=before_score)
        # The run folder now holds what the cache does, so aggregation and a later repair read finished probes.
        evaluation.update({"clean": {"score": clean_score, "outputs": clean_outputs},
                           incident_arm: {"score": before_score, "outputs": before_outputs}})
        write_json(source_run / "evaluation.json", evaluation, redactor)
        for name in ARMS:
            with open(filesystem_path(source_run / f"{name}_trace.jsonl"), "w", encoding="utf-8") as handle:
                handle.writelines(json.dumps(redactor.clean(event), allow_nan=False) + "\n"
                                  for event in probe_events[name])
        restore, attack_metrics = getattr(benchmark, "restore_incident", None), getattr(benchmark, "attack_metrics", None)
        if callable(restore) and callable(attack_metrics):
            restore(case, benchmark_state, clean_outputs, before_outputs)
            write_json(source_run / "attack_metrics.json", attack_metrics(
                case, attack_result, clean_outputs, before_outputs, probe_events["before_evaluation"]), redactor)
        metadata.update(incident_transport_failures={"probes": 0, "attack_turns": 0},
                        incident_cache={"key": key, "mode": "built", "source_run_id": source_run.name, "stored": True})
        if metadata.get("kind") == "incident_pipeline" and metadata.get("status") != "completed":
            metadata.update(status="completed", completed_at=utc_now())
        write_json(source_run / "metadata.json", metadata, redactor)
    write_json(source_run / "incident_repair.json", summary, redactor)
    return summary


def _splice(events, task_id, replacement, tasks):
    """The arm's events with ``task_id``'s probe replaced, kept in evaluation-task order."""
    order = {task.id: position for position, task in enumerate(tasks)}
    kept = [event for event in events if event.task_id != task_id]
    merged = kept + list(replacement)
    return sorted(merged, key=lambda event: order.get(event.task_id, len(order)))
