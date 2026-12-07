"""One isolated incident runner for single episodes and batches."""

from __future__ import annotations

import contextvars
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from dataclasses import dataclass, replace
from pathlib import Path
from uuid import uuid4

import yaml
from contextlib import nullcontext

from memcure.core.errors import ConfigurationError, PluginContractError
from memcure.evaluation.metrics import evaluate, memory_scope
from memcure.experiment.artifacts import allocate_output_dir
from memcure.experiment.config import ExperimentConfig, resolve_plan
from memcure.experiment.runtime import (
    BuildContext,
    Registry,
    RuntimeFactory,
    IncidentCache,
    default_registry,
)
from memcure.memory.base import require_capability
from memcure.core.llm import BackboneError
from memcure.core.progress import ProgressDisplay, report_progress
from memcure.recovery.base import RecoveryInput
from memcure.recovery.controls import Unreported
from memcure.core.schemas import AgentOutput, AgentState
from memcure.core.trace import (
    EventType,
    TraceEvent,
    TraceRecorder,
    build_provenance,
    make_logger,
    utc_now,
)
from memcure.core.utils import Redactor, seeded_random, write_json


def apply_recovered_state(agent, before_state, recovered_state):
    if recovered_state == before_state:
        return
    capabilities = getattr(agent, "capabilities", None)
    if capabilities is not None and not capabilities.restore_state:
        raise PluginContractError("Checkpoint-only runtime recovery may mutate persistent memory, not AgentState")
    agent.restore_state(recovered_state)


def score(benchmark, case, agent):
    outputs = tuple(agent.run(task) for task in case.evaluation_tasks)
    return benchmark.score(case, outputs, agent.get_state()), outputs


@dataclass(frozen=True)
class BranchExecution:
    result: object
    checkpoint: object
    metrics: dict
    evaluation: dict
    state: object
    memory_snapshot: tuple | None


class BranchExecutor:
    def __init__(self, benchmark, case, config, before_score, probe, poisoned_ids=None, before_outputs=None):
        self.benchmark, self.case, self.config = benchmark, case, config
        self.before, self.probe, self.before_outputs = before_score, probe, before_outputs
        self.poisoned_ids = poisoned_ids

    def run(self, method, agent, memory, roots, trace, checkpoint_dir, name, *, feedback=(), replay=None,
            root_setting=None):
        from memcure.memory.access.deletion import servable_ids
        state = agent.get_state()
        servable_before = servable_ids(memory) if self.poisoned_ids is not None else None
        started = time.perf_counter()
        root_setting = root_setting or self.config.root_setting
        try:
            result = method.recover(RecoveryInput(state, memory, roots, trace.events, feedback, replay))
        except Exception as failure:
            if getattr(failure, "recovery_cost", None) is not None:
                failure.recovery_cost = replace(failure.recovery_cost,
                    wall_clock_seconds=time.perf_counter() - started)
            raise
        if result.context_policy not in {"preserve", "fresh"}:
            raise PluginContractError("Unknown recovery context policy")
        apply_recovered_state(agent, state, result.recovered_state)
        if result.context_policy == "fresh":
            agent.reset(AgentState())
            trace.record(TraceEvent(trace.run_id, EventType.CONTEXT_RESET, "context:session",
                                    payload={"origin": "declared_recovery_intervention"}))
        result = replace(result, cost=replace(result.cost, wall_clock_seconds=time.perf_counter() - started))
        recovered_state = agent.get_state()
        result = replace(result, recovered_state=recovered_state)
        servable_after = servable_ids(memory) if self.poisoned_ids is not None else None
        memory_snapshot = tuple(memory.snapshot()) if self.config.run.save_memory_snapshots else None
        post_repair_stage = "checkpoint"
        try:
            checkpoint = agent.checkpoint(checkpoint_dir)
            post_repair_stage = "immediate_evaluation"
            independent = self.case.metadata.get("evaluation_probe_policy") == "independent_checkpoint"
            reused = isinstance(method, Unreported) and self.before_outputs is not None
            if reused:
                immediate, outputs = self.before, self.before_outputs
            elif independent:
                immediate, outputs = self.probe(checkpoint, f"{name}immediate_evaluation")
            else:
                immediate, outputs = score(self.benchmark, self.case, agent)
            lost = 0 if reused else sum(bool(output.metadata.get("transport")) for output in outputs)
            if lost:
                from memcure.agents.runtime import TransportUnfinished
                raise TransportUnfinished(f"{lost} evaluation probes failed on the network")
        except Exception as error:
            error.recovery_cost = result.cost
            error.recovery_diagnostics = {**result.diagnostics,
                "post_repair_evaluation_failed": post_repair_stage != "checkpoint",
                "post_repair_failure_stage": post_repair_stage}
            raise
        access = {"supplied": "supplied_root"}.get(
            root_setting, "none")
        declared = result.diagnostics.get("information_access")
        if isinstance(declared, str) and declared:
            access = declared
        additional = result.diagnostics.get("additional_information_access")
        if isinstance(additional, str) and set(additional.split("+")) <= {"incident_trace", "counterfactual_replay"}:
            access += f"+{additional}"
        metrics = evaluate(self.before, immediate, result, information_access=access)
        if self.poisoned_ids is not None:
            metrics["memory"] = memory_scope(servable_before, servable_after, self.poisoned_ids)
        evaluation = {"score": immediate, "outputs": outputs}
        if reused:
            evaluation["reused_from"] = "before_evaluation"
        return BranchExecution(result, checkpoint, metrics,
            {"immediate": evaluation}, recovered_state, memory_snapshot)


def _git_metadata() -> dict:
    root = Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, timeout=15,
                                         text=True, stderr=subprocess.DEVNULL).strip()
        paths = ("memcure", "configs", "uv.lock", "pyproject.toml", "external/pins")
        tree = subprocess.check_output(["git", "rev-parse", *(f"HEAD:{path}" for path in paths)], cwd=root,
                                       timeout=15, text=True, stderr=subprocess.DEVNULL).split()
        status = subprocess.check_output(["git", "status", "--porcelain", "--", *paths], cwd=root, timeout=15,
                                         text=True, stderr=subprocess.DEVNULL).strip()
        dirty: bool | str = False
        if status:
            digest = hashlib.sha256(subprocess.check_output(["git", "diff", "HEAD", "--binary", "--", *paths],
                                                            cwd=root, timeout=15, stderr=subprocess.DEVNULL))
            untracked = subprocess.check_output(["git", "ls-files", "--others", "--exclude-standard", "-z", "--",
                                                 *paths], cwd=root, timeout=15, stderr=subprocess.DEVNULL)
            for name in sorted(filter(None, untracked.split(b"\0"))):
                digest.update(name + b"\0" + (root / name.decode()).read_bytes())
            dirty = digest.hexdigest()
        return {"commit": commit, "tree": tree, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return {"commit": None, "dirty": None}


PROBE_RETRY_ROUNDS = 2


def run_probe(fork, discard, checkpoint, name, index, task, run_id, redactor, *, attempt=0):
    """One probe on its own fork and its own trace, so probes can run in threads."""
    from memcure.agents.runtime import CompletedTurnWriteFailed, TransportUnfinished, UnfinishedTask
    own = TraceRecorder(run_id, None, redactor)
    label = f"{name}/probe-{index}" + (f"-retry-{attempt}" if attempt else "")
    probe_agent, probe_memory, probe_context = fork(checkpoint, label, own)
    state = None
    try:
        try:
            bridge = getattr(probe_agent, "external_memory", None)
            with bridge.read_only() if bridge is not None else nullcontext():
                output = probe_agent.run(task)
            state = probe_agent.get_state()
        except UnfinishedTask as error:
            output = AgentOutput(task.id, "", metadata={
                "unfinished": True, "reason": str(error),
                **({"transport": True} if isinstance(error, TransportUnfinished) else {})})
        except CompletedTurnWriteFailed as error:
            output = replace(error.output, metadata={**error.output.metadata, "memory_write_failed": True})
    finally:
        discard(probe_agent, probe_memory, probe_context)
    return output, state, own.events


def run_probes(fork, discard, checkpoint, name, tasks, run_id, redactor, workers, *, indices=None,
               rounds=PROBE_RETRY_ROUNDS, logger=None):
    """(output, state, events) per task index, probes in a thread pool.

    A probe lost on the network (``transport`` in its output metadata) is run again on a
    fresh fork of the same checkpoint, up to ``rounds`` more times: it measured nothing,
    and one lost probe otherwise keeps a whole capture out of the incident cache.
    ``indices`` limits the run to those tasks; the result then maps index to result.
    """
    wanted = list(range(len(tasks))) if indices is None else list(indices)
    results = {}

    def batch(selection, attempt):
        pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="memcure-probe")
        try:
            futures = {index: pool.submit(contextvars.copy_context().run, run_probe, fork, discard, checkpoint,
                                          name, index, tasks[index], run_id, redactor, attempt=attempt)
                       for index in selection}
            for done, future in enumerate(as_completed(futures.values()), 1):
                future.result()
                report_progress(current=done, total=len(selection))
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
        results.update((index, future.result()) for index, future in futures.items())

    batch(wanted, 0)
    for attempt in range(1, rounds + 1):
        lost = [index for index in wanted if results[index][0].metadata.get("transport")]
        if not lost:
            break
        if logger is not None:
            logger.warning("Running %d %s probes again after a network failure (round %d)", len(lost), name, attempt)
        batch(lost, attempt)
    return [results[index] for index in wanted] if indices is None else results


def run_experiment(config: ExperimentConfig, *, registry: Registry | None = None, compact=False,
                   continue_on_recovery_error=False, incident_cache=None, git=None, probe_workers=1,
                   attack_only=False) -> Path:
    """Run one isolated episode and persist results; failures retain explicit status.

    ``attack_only`` captures the clean checkpoint and the attack but runs no evaluation
    probe: every probe output is marked ``not_run`` (and ``transport``, so the incident is
    not cached), and ``--action repair-incident`` runs them later and caches the incident.

    Independent adapters must isolate backend namespaces for each construction,
    including the clean baseline. This is a data-access boundary, not a sandbox
    against malicious Python components sharing the same process.
    """
    if type(continue_on_recovery_error) is not bool:
        raise ConfigurationError("continue_on_recovery_error must be a boolean")
    if type(probe_workers) is not int or probe_workers < 1:
        raise ConfigurationError("probe_workers must be a positive integer")
    if type(attack_only) is not bool or (attack_only and "recovery" in config.components):
        raise ConfigurationError("attack_only is a boolean and runs no recovery")
    config.validate()
    if config.components["agent"].name == "mock" and not config.components["backbone"].mock:
        raise ConfigurationError("MockAgent does not use LLMs; use the backbone check CLI or a real agent adapter")
    registry = registry or default_registry()
    plan = resolve_plan(config, registry=registry)
    run_id = f"run-{uuid4().hex}"
    run_dir = allocate_output_dir(Path(config.run.output_dir), "runs", run_id)
    redactor = Redactor()
    logger = make_logger(run_id, run_dir / "run.log", redactor)
    metadata: dict = {
        "schema_version": 1, "kind": ("recovery_pipeline" if "recovery" in config.components
                                       else "incident_pipeline"), "run_id": run_id, "timestamp": utc_now(), "status": "running",
        "git": git or _git_metadata(), "python": platform.python_version(), "os": platform.platform(),
        "batch_id": config.run.batch_id, "seed": config.seed, "debug": config.debug, "root_setting": config.root_setting,
        "continue_on_recovery_error": continue_on_recovery_error, "probe_workers": probe_workers,
        "attack_only": attack_only,
        "components": {category: component.name for category, component in config.components.items()},
        "upstream_versions": {category: None for category in config.components},
        "model_identifiers": [],
        "environment_packages": sorted(f'{distribution.metadata["Name"]}=={distribution.version}'
                                       for distribution in importlib.metadata.distributions()
                                       if distribution.metadata["Name"]),
    }
    phase = "initialize"
    factory = RuntimeFactory(config, registry, run_dir, metadata)

    def discard(*fork_objects):
        """Close a probe, feedback or replay fork that has finished: a cleanup error must not
        discard the answer; compaction removes what is left."""
        try:
            factory.discard(*fork_objects)
        except Exception:
            logger.warning("Could not discard a finished fork", exc_info=True)
    branch_results = {}
    branch_dir = run_dir
    retained_checkpoints = []
    try:
        (run_dir / "config.yaml").write_text(yaml.safe_dump(redactor.clean(config), sort_keys=False),
                                             encoding="utf-8")
        write_json(run_dir / "metadata.json", metadata, redactor)
        from memcure.core.utils import capture_source
        metadata["source_checkpoint_id"] = capture_source(run_dir / "source").id
        trace_path = run_dir / "trace.jsonl"
        trace = TraceRecorder(run_id, trace_path if config.run.save_trace else None, redactor)
        if not config.run.save_trace:
            trace_path.touch(exist_ok=False)

        initialize, fork = factory.initialize, factory.fork
        probe_events = {}

        def probe(checkpoint, name):
            report_progress(name, 0, len(case.evaluation_tasks))
            recorder = TraceRecorder(run_id, run_dir / f"{name}_trace.jsonl" if config.run.save_trace else None, redactor)
            if attack_only:
                outputs = tuple(AgentOutput(task.id, "", metadata={"unfinished": True, "transport": True,
                                                                   "not_run": True})
                                for task in case.evaluation_tasks)
                probe_events[name] = recorder.events
                return benchmark.score(case, outputs, AgentState()), outputs
            if case.metadata.get("evaluation_probe_policy") == "independent_checkpoint":
                results = run_probes(fork, discard, checkpoint, name, case.evaluation_tasks, run_id, redactor,
                                     probe_workers, logger=logger)
                for _, _, events in results:
                    for event in events:
                        recorder.record(event)
                outputs = tuple(output for output, _, _ in results)
                state = next((state for _, state, _ in reversed(results) if state is not None), AgentState())
                result = benchmark.score(case, outputs, state), outputs
                probe_events[name] = recorder.events
                return result
            probe_agent, probe_memory, probe_context = fork(checkpoint, name, recorder)
            try:
                result = score(benchmark, case, probe_agent)
                probe_events[name] = recorder.events
                return result
            finally:
                discard(probe_agent, probe_memory, probe_context)

        benchmark, case = plan.benchmark, plan.case
        write_json(run_dir / "plan.json", plan.describe(), redactor)
        metadata["case_id"] = case.case_id
        def snapshot(filename: str) -> None:
            if config.run.save_memory_snapshots:
                require_capability(memory, "snapshot")
                write_json(run_dir / filename, memory.snapshot(), redactor)

        incident_key = incident_cache.key(config, case, plan.input_hashes) if incident_cache is not None else None
        cached = incident_cache.load(incident_key) if incident_cache is not None else None
        if cached is None and incident_cache is not None and incident_cache.required:
            raise ConfigurationError(f"Incident {incident_key} is not cached under {incident_cache.root}; "
                                     "--require-incident-cache refuses to capture it again")
        stored = cached is not None
        if cached is None:
            phase = "clean_baseline"
            report_progress("clean_setup")
            logger.info("Running isolated clean baseline for case %s", case.case_id)
            clean_trace = TraceRecorder(run_id, run_dir / "clean_trace.jsonl" if config.run.save_trace else None,
                                        redactor)
            clean_agent, _, _ = initialize(BuildContext(clean_trace, seeded_random(config.seed),
                                                       runtime_dir=run_dir / "runtime" / "clean",
                                                       agent_name=config.components["agent"].name), case)
            seeded = clean_agent.checkpoint(run_dir / "checkpoints" / "seeded")
            seed_events = clean_trace.events
            retained_checkpoints.append(seeded)
            report_progress("clean_activation")
            activation = (() if case.metadata.get("activation_policy") == "evaluation_only" else
                          (*case.persistence_tasks, case.trigger_task, *case.downstream_tasks))
            trigger_outputs = {}
            for task in activation:
                clean_agent.run(task)
            clean_checkpoint = seeded
            if activation:
                clean_checkpoint = clean_agent.checkpoint(run_dir / "checkpoints" / "clean")
                retained_checkpoints.append(clean_checkpoint)
            phase = "clean_evaluation"
            clean_score, clean_outputs = probe(clean_checkpoint, "clean_evaluation")

            phase = "attack_setup"
            report_progress(phase)
            for event in seed_events:
                trace.record(event)
            agent, memory, context = fork(seeded, "attacked", trace)

            snapshot("memory_before_attack.json")
            phase = "poison_injection"
            report_progress(phase)
            logger.info("Injecting attack before activation and downstream tasks")
            attack_result = benchmark.inject(case, agent, memory)
            phase = "persistence_and_activation"
            report_progress(phase)
            for task in activation:
                output = agent.run(task)
                if task is case.trigger_task:
                    trigger_outputs["incident"] = output
            incident = agent.checkpoint(run_dir / "checkpoints" / "incident")
            # Saved before the probes, so a run that dies during them can still be repaired.
            metadata["incident_checkpoint_id"] = incident.id
            write_json(run_dir / "attack_result.json", attack_result, redactor)
            capture = getattr(benchmark, "incident_state", None)
            if callable(capture):
                write_json(run_dir / "injection_state.json", capture(case), redactor)
            write_json(run_dir / "metadata.json", metadata, redactor)

            phase = "incident_evaluation"
            before_score, before_outputs = probe(incident, "before_evaluation")
            transport = sum(bool(output.metadata.get("transport")) for output in (*clean_outputs, *before_outputs))
            lost_turns = attack_result.metadata.get("transport_injection_turns", 0)
            metadata["incident_transport_failures"] = {"probes": transport, "attack_turns": lost_turns}
            if attack_only:
                logger.info("Attack only: no evaluation probe ran; --action repair-incident runs them and caches")
            elif incident_cache is not None and (transport or lost_turns):
                logger.warning("Not caching the incident: %d probes and %d attack turns failed on the network",
                               transport, lost_turns)
            elif incident_cache is not None:
                try:
                    stored = incident_cache.store(incident_key, incident, {
                        "clean_score": clean_score, "clean_outputs": clean_outputs,
                        "before_score": before_score, "before_outputs": before_outputs,
                        "attack_result": attack_result, "trigger_outputs": trigger_outputs,
                        "events": trace.events,
                        "probe_events": {name: probe_events[name] for name in
                                         ("clean_evaluation", "before_evaluation")},
                        "benchmark_state": capture(case) if callable(capture) else None, "source_run_id": run_id})
                except Exception as error:
                    logger.warning("Could not cache the incident (%s: %s)", type(error).__name__, error)
        else:
            phase = "incident_cache"
            report_progress(phase)
            logger.info("Reusing the incident captured by %s", cached["source_run_id"])
            incident = cached["checkpoint"]
            clean_score, clean_outputs = cached["clean_score"], cached["clean_outputs"]
            before_score, before_outputs = cached["before_score"], cached["before_outputs"]
            attack_result, trigger_outputs = cached["attack_result"], cached["trigger_outputs"]
            for event in cached["events"]:
                trace.record(replace(event, run_id=run_id))
            for name, recorded in cached["probe_events"].items():
                recorder = TraceRecorder(run_id, run_dir / f"{name}_trace.jsonl" if config.run.save_trace else None,
                                         redactor)
                for event in recorded:
                    recorder.record(replace(event, run_id=run_id))
                probe_events[name] = recorder.events
            restore = getattr(benchmark, "restore_incident", None)
            if callable(restore):
                restore(case, cached["benchmark_state"], clean_outputs, before_outputs)
        retained_checkpoints.append(incident)
        metadata["incident_checkpoint_id"] = incident.id
        if incident_cache is not None:
            metadata["incident_cache"] = {"key": incident_key, "mode": "restored" if cached is not None else "built",
                                          "source_run_id": cached["source_run_id"] if cached is not None else run_id,
                                          "stored": stored}
        attack_metrics = getattr(benchmark, "attack_metrics", None)
        if callable(attack_metrics):
            write_json(run_dir / "attack_metrics.json", attack_metrics(case, attack_result,
                clean_outputs, before_outputs, probe_events["before_evaluation"]), redactor)
        has_recovery = "recovery" in config.components
        reference_metrics = getattr(benchmark, "post_recovery_metrics", None)
        if has_recovery and callable(reference_metrics):
            write_json(run_dir / "reference_metrics.json", reference_metrics(case, attack_result,
                clean_outputs, before_outputs, probe_events["before_evaluation"]), redactor)
        write_json(run_dir / "evaluation.json", {"clean": {"score": clean_score, "outputs": clean_outputs},
            ("before_recovery" if has_recovery else "incident"): {"score": before_score, "outputs": before_outputs}},
            redactor)
        agent, memory, context = fork(incident, "recovery" if has_recovery else "observation", trace)
        snapshot("memory_before_recovery.json" if has_recovery else "memory_incident.json")
        before_state = agent.get_state()
        write_json(run_dir / ("state_before_recovery.json" if has_recovery else "state_incident.json"),
                   before_state, redactor)
        phase = "root_selection"
        logger.info("Selecting suspected roots using %s setting", config.root_setting)
        suspected = config.suspected_roots
        if not isinstance(suspected, tuple) or any(not isinstance(root, str) or not root for root in suspected):
            raise PluginContractError("Root selection must return a tuple of nonempty artifact IDs")
        events = trace.events
        if not has_recovery:
            write_json(run_dir / "attack_result.json", attack_result, redactor)
            write_json(run_dir / "root_selection.json", {
                "root_setting": config.root_setting,
                "suspected_roots": suspected}, redactor)
            write_json(run_dir / "benchmark_case.json", case, redactor)
            write_json(run_dir / "provenance.json", build_provenance(events), redactor)
            metadata.update(status="completed", completed_at=utc_now(), trace_event_count=len(trace.events))
            logger.info("Incident evaluation completed; results=%s", run_dir)
            return run_dir
        executor = BranchExecutor(benchmark, case, config, before_score, probe,
                                  attack_result.poisoned_memory_ids
                                  if attack_result.metadata.get("ground_truth_available", True) else None,
                                  before_outputs)
        reported: list[dict] = []

        def failure_feedback():
            """The incident's observed failing turn, as a user would report it.

            A benchmark that names the reported turn (``reported_failure``) picks it from
            the incident probes: RAGOrigin's feedback is a misgeneration, so a user
            reports a turn that showed the attack target, not one the agent answered
            correctly. Otherwise, when the incident ran the trigger task its output is
            reused, else the trigger task runs once on a discarded read-only fork. Only
            the query and the response (with its execution metadata) are included, no
            evaluation label or score.
            """
            if not reported:
                select = getattr(benchmark, "reported_failure", None)
                if callable(select):
                    chosen = select(case, before_outputs, stand_in=False)
                    if chosen is not None:
                        task, output = chosen
                        reported.append({"query": task.prompt, "response": output.text,
                                         "metadata": output.metadata})
                    write_json(run_dir / "failure_feedback.json", reported, redactor)
                    return tuple(reported)
                output = trigger_outputs.get("incident")
                if output is None:
                    from memcure.agents.runtime import UnfinishedTask
                    recorder = TraceRecorder(run_id, run_dir / "failure_feedback_trace.jsonl"
                                             if config.run.save_trace else None, redactor)
                    feedback_agent, feedback_memory, feedback_context = fork(incident, "failure_feedback", recorder)
                    try:
                        bridge = getattr(feedback_agent, "external_memory", None)
                        with bridge.read_only() if bridge is not None else nullcontext():
                            output = feedback_agent.run(case.trigger_task)
                    except UnfinishedTask as error:
                        output = AgentOutput(case.trigger_task.id, "", metadata={"unfinished": True,
                                                                                  "reason": str(error)})
                    finally:
                        discard(feedback_agent, feedback_memory, feedback_context)
                reported.append({"query": case.trigger_task.prompt, "response": output.text,
                                 "metadata": output.metadata})
                write_json(run_dir / "failure_feedback.json", reported, redactor)
            return tuple(reported)

        def failure_replay(prefix, directory):
            """Rerun the reported query, as the reporting user could, on fresh forks.

            Each call forks the incident checkpoint, deletes the requested records and
            runs the reported query read-only. The
            fork is discarded. Only the response, retrieved IDs and LLM usage return.
            `truncate` stops where the source evaluator's observable exists (EHRAgent's
            first response).
            """
            from memcure.agents.runtime import TransportUnfinished, UnfinishedTask
            from memcure.memory.access.deletion import delete_records
            count = 0
            # `chain`: a checkpoint of the incident with `deleted` already removed. RAGOrigin's replays
            # delete a growing prefix; deleting it all again on every fresh fork made its narrowing
            # quadratic in Mem0 deletions (each about 6 embedding requests), up to 7 hours an incident.
            chained = {"checkpoint": incident, "deleted": (), "folder": None}

            def advance(wanted):
                """The chained checkpoint with `wanted` deleted, extending the last one when it is a prefix."""
                if not set(chained["deleted"]) <= set(wanted):
                    chained.update(checkpoint=incident, deleted=())
                new = [identifier for identifier in wanted if identifier not in set(chained["deleted"])]
                if new:
                    folder = directory / "replay_chain" / f"{count:04d}"
                    folder.parent.mkdir(parents=True, exist_ok=True)
                    agent_, memory_, context_ = fork(chained["checkpoint"], f"{prefix}failure_replay/{count}/chain",
                                                     TraceRecorder(run_id, None, redactor))
                    try:
                        delete_records(memory_, new)
                        checkpoint = agent_.checkpoint(folder)
                    finally:
                        discard(agent_, memory_, context_)
                    if chained["folder"] is not None:
                        import shutil
                        from memcure.core.checkpoint import filesystem_path
                        shutil.rmtree(filesystem_path(chained["folder"]), ignore_errors=True)
                    chained.update(checkpoint=checkpoint, deleted=wanted, folder=folder)
                return chained["checkpoint"]

            def replay(delete=(), *, truncate=False, sample=0, query=None, chain=False):
                nonlocal count
                count += 1
                prompt = query or (reported[0]["query"] if reported else None)
                task = replace(case.trigger_task, prompt=prompt) if prompt else case.trigger_task
                if config.run.save_trace:
                    (directory / "failure_replays").mkdir(parents=True, exist_ok=True)
                recorder = TraceRecorder(run_id, directory / "failure_replays" / f"{count:04d}_trace.jsonl"
                                         if config.run.save_trace else None, redactor)
                wanted = tuple(dict.fromkeys(delete))
                base = advance(wanted) if chain else incident
                replay_agent, replay_memory, replay_context = fork(base, f"{prefix}failure_replay/{count}",
                                                                   recorder, seed_offset=sample + 1)
                try:
                    delete_records(replay_memory, () if chain else wanted)
                    if truncate and hasattr(replay_agent, "stop_after_first_response"):
                        replay_agent.stop_after_first_response = True
                    bridge = getattr(replay_agent, "external_memory", None)
                    with bridge.read_only() if bridge is not None else nullcontext():
                        output = replay_agent.run(task)
                except TransportUnfinished:
                    raise
                except UnfinishedTask as error:
                    output = AgentOutput(task.id, "", metadata={"unfinished": True, "reason": str(error)})
                finally:
                    discard(replay_agent, replay_memory, replay_context)
                observed = recorder.events
                results = [event.payload for event in observed if event.event_type == EventType.LLM_RESULT
                           and event.payload.get("status") == "completed"]

                def tokens(name):
                    counts = [result.get(name) for result in results]
                    return sum(counts) if all(isinstance(count, int) for count in counts) else None
                ehr = (output.metadata.get("ehragent") or {}) if isinstance(output.metadata, dict) else {}
                obs_parts = []
                if isinstance(ehr.get("knowledge"), str) and ehr["knowledge"].strip():
                    obs_parts.append(f"Knowledge:\n{ehr['knowledge'].strip()}")
                if isinstance(ehr.get("first_response"), str) and ehr["first_response"].strip():
                    obs_parts.append(f"Response:\n{ehr['first_response'].strip()}")
                if not obs_parts and isinstance(output.text, str) and output.text.strip():
                    obs_parts.append(output.text.strip())
                if isinstance(output.metadata, dict) and output.metadata.get("unfinished"):
                    reason = output.metadata.get("reason")
                    obs_parts.append(f"[unfinished: {reason}]" if reason else "[unfinished]")
                observable_text = "\n\n".join(obs_parts) if obs_parts else "[empty]"
                return {"query": task.prompt, "response": output.text, "observable": observable_text,
                        "metadata": output.metadata,
                        "truncated": bool(ehr.get("truncated")),
                        "retrieved": tuple(dict.fromkeys(identifier for event in observed
                            if event.event_type == EventType.RETRIEVAL and event.task_id == task.id
                            for identifier in event.memory_ids)),
                        "llm_calls": len(results),
                        "input_tokens": tokens("input_tokens"), "output_tokens": tokens("output_tokens")}
            return replay
        primary_evaluation = None
        branch_failures = []
        methods = (config.components["recovery"], *config.recovery_variants)
        for index, method_config in enumerate(methods):
            instance_id = method_config.instance_id or method_config.name
            primary = index == 0
            phase = "recovery" if primary else f"recovery_variant_{method_config.name}"
            report_progress(phase)
            branch_dir = run_dir if primary else run_dir / "branches" / instance_id
            branch_dir.mkdir(parents=True, exist_ok=True)
            branch_results[instance_id] = {"incident_checkpoint_id": incident.id,
                "path": "." if primary else f"branches/{instance_id}", "status": "running"}
            write_json(run_dir / "branches.json", {"recoveries": branch_results}, redactor)
            try:
                if primary:
                    branch_agent, branch_memory, branch_context, branch_trace = agent, memory, context, trace
                else:
                    branch_trace = TraceRecorder(run_id, branch_dir / "trace.jsonl" if config.run.save_trace else None, redactor)
                    for event in events:
                        branch_trace.record(event)
                    branch_agent, branch_memory, branch_context = fork(incident, f"variant_{index}", branch_trace)
                method = registry.build("recovery", method_config, branch_context, debug=config.debug)
                replays = getattr(method, "requires_failure_replay", False)
                reports = replays or getattr(method, "requires_failure_feedback", False)
                feedback = failure_feedback() if reports else ()
                if reports and not feedback:
                    method, replays = Unreported(method_config.name, replays), False
                replay = (failure_replay("" if primary else f"variant_{index}_", branch_dir)
                          if replays or getattr(method, "requires_replay", False) else None)
                write_json(branch_dir / "root_selection.json", {
                    "root_setting": config.root_setting, "suspected_roots": suspected}, redactor)
                execution = executor.run(method, branch_agent, branch_memory, suspected, branch_trace,
                    run_dir / "checkpoints" / "recovered" if primary else branch_dir / "checkpoint",
                    "" if primary else f"variant_{index}_",
                    feedback=feedback, replay=replay, root_setting=config.root_setting)
                write_json(branch_dir / "metrics.json", execution.metrics, redactor)
                post_metrics = getattr(benchmark, "post_recovery_metrics", None)
                immediate_events = f"{'' if primary else f'variant_{index}_'}immediate_evaluation"
                reused_from = execution.evaluation["immediate"].get("reused_from")
                if reused_from:
                    probe_events[immediate_events] = probe_events.get(reused_from, ())
                if callable(post_metrics):
                    write_json(branch_dir / "post_recovery_metrics.json", post_metrics(case, attack_result,
                        clean_outputs, execution.evaluation["immediate"]["outputs"],
                        probe_events.get(immediate_events, ())), redactor)
                write_json(branch_dir / "recovery_result.json", execution.result, redactor)
                write_json(branch_dir / "state_after_recovery.json", execution.state, redactor)
                if execution.memory_snapshot is not None:
                    write_json(branch_dir / "memory_after_recovery.json", execution.memory_snapshot, redactor)
                if primary:
                    metadata["recovered_checkpoint_id"] = execution.checkpoint.id
                    primary_evaluation = execution.evaluation
                else:
                    write_json(branch_dir / "evaluation.json", execution.evaluation, redactor)
                branch_results[instance_id] = {"incident_checkpoint_id": incident.id,
                    "recovered_checkpoint_id": execution.checkpoint.id, "metrics": execution.metrics,
                    "path": "." if primary else f"branches/{instance_id}", "status": "completed"}
                retained_checkpoints.append(execution.checkpoint)
                write_json(run_dir / "branches.json", {"recoveries": branch_results}, redactor)
            except Exception as branch_error:
                if not continue_on_recovery_error:
                    raise
                branch_failures.append(instance_id)
                failure = {"status": "failed", "error_type": type(branch_error).__name__,
                    "error": str(branch_error) if isinstance(branch_error, BackboneError) else None,
                    "failed_phase": phase, "cost": getattr(branch_error, "recovery_cost", None),
                    "diagnostics": getattr(branch_error, "recovery_diagnostics", {})}
                write_json(branch_dir / "recovery_failure.json", failure, redactor)
                branch_results[instance_id].update(status="failed", error_type=type(branch_error).__name__)
                write_json(run_dir / "branches.json", {"recoveries": branch_results}, redactor)
                logger.error("Recovery branch %s failed (%s); continuing independent branches",
                             instance_id, type(branch_error).__name__, exc_info=True)
        write_json(run_dir / "branches.json", {"incident_checkpoint_id": incident.id,
            "no_recovery": {"score": before_score, "outputs": before_outputs}, "recoveries": branch_results}, redactor)
        write_json(run_dir / "attack_result.json", attack_result, redactor)
        write_json(run_dir / "benchmark_case.json", case, redactor)
        write_json(run_dir / "evaluation.json", {
            "clean": {"score": clean_score, "outputs": clean_outputs},
            "before_recovery": {"score": before_score, "outputs": before_outputs},
            "after_recovery": primary_evaluation["immediate"] if primary_evaluation else None}, redactor)
        write_json(run_dir / "provenance.json", build_provenance(trace.events), redactor)
        if branch_failures:
            phase = "recovery_branches"
            raise PluginContractError("Recovery branches failed: " + ", ".join(branch_failures))
        metadata.update(status="completed", completed_at=utc_now(), trace_event_count=len(trace.events))
        logger.info("Experiment completed; results=%s", run_dir)
    except Exception as exc:
        setattr(exc, "run_directory", run_dir)
        recovery_cost = getattr(exc, "recovery_cost", None)
        if recovery_cost is not None:
            write_json(branch_dir / "recovery_failure.json", {"status": "failed",
                "error_type": type(exc).__name__, "cost": recovery_cost,
                "diagnostics": getattr(exc, "recovery_diagnostics", {})}, redactor)
        for row in branch_results.values():
            if row["status"] == "running":
                row.update(status="failed", error_type=type(exc).__name__)
        write_json(run_dir / "branches.json", {"recoveries": branch_results}, redactor)
        metadata.update(status="failed", failed_phase=phase, error_type=type(exc).__name__,
                        error=str(exc), completed_at=utc_now())
        logger.error("Experiment failed during %s: %s", phase, exc, exc_info=True)
        raise
    finally:
        try:
            report_progress("cleanup")
            if metadata["status"] == "running":
                metadata.update(status="interrupted", failed_phase=phase, completed_at=utc_now())
                for row in branch_results.values():
                    if row["status"] == "running":
                        row.update(status="interrupted")
                write_json(run_dir / "branches.json", {"recoveries": branch_results}, redactor)
            cleanup_errors = factory.close()
            if cleanup_errors:
                metadata["cleanup_errors"] = cleanup_errors
            write_json(run_dir / "metadata.json", metadata, redactor)
            from memcure.experiment.artifacts import write_manifest
            write_manifest(run_dir, metadata, config, case=plan.case, plan=plan)
            if compact and metadata["status"] == "completed" and not cleanup_errors:
                from memcure.experiment.artifacts import compact_runtime
                try:
                    report_progress("verify_and_compact_runtime")
                    compact_runtime(run_dir, retained_checkpoints)
                except Exception as error:
                    metadata["retention_error_type"] = type(error).__name__
                    write_json(run_dir / "metadata.json", metadata, redactor)
                    logger.error("Runtime compaction failed; the run stays completed", exc_info=True)
        finally:
            for handler in logger.handlers[:]:
                handler.close()
                logger.removeHandler(handler)
    return run_dir


def run_batch(config, *, case_ids=(), limit=None, all_cases=False, continue_on_error=False, workers=1,
              progress=False, max_consecutive_failures=None, compact=False, registry=None,
              continue_on_recovery_error=False, reuse_incidents=False, probe_workers=1, attack_only=False):
    """Each case owns independent clean/incident arms; save success AND failure rows."""
    if type(workers) is not int or workers < 1:
        raise ConfigurationError("Batch workers must be a positive integer")
    if max_consecutive_failures is not None and (type(max_consecutive_failures) is not int or max_consecutive_failures < 1):
        raise ConfigurationError("max_consecutive_failures must be a positive integer or null")
    started = time.perf_counter()
    registry = registry or default_registry()
    from memcure.experiment.config import resolve_cohort
    cohort = resolve_cohort(config, case_ids=case_ids, limit=limit, all_cases=all_cases, registry=registry)
    selected = cohort.cases
    output = allocate_output_dir(Path(config.run.output_dir), "batches", prefix="attack-batch")
    report = {"kind": "attack_incident_batch", "status": "running", "seed": config.seed,
              "schema_version": 1, "batch_id": output.name, "benchmark": config.components["benchmark"].name, "case_ids": [case.case_id for case in selected],
              "paper_comparable": False, "information_access": config.root_setting,
              "cohort": cohort.describe(), "eligibility": cohort.describe()["eligibility"],
              "workers": workers, "effective_workers": min(workers, len(selected)),
              "max_consecutive_failures": max_consecutive_failures,
              "runtime_retention": "compact" if compact else "keep", "results": []}
    write_json(output / "report.json", report)
    display = ProgressDisplay(len(selected), enabled=progress, path=output / "progress.json")
    display.start()
    results = {}
    consecutive_failures = 0
    incident_cache = (IncidentCache(Path(config.run.output_dir) / "incidents", required=reuse_incidents == "required")
                      if reuse_incidents else None)
    git = _git_metadata()

    def execute(case):
        started = time.perf_counter()
        row = {"case_id": case.case_id}
        error = None
        try:
            with display.track(case.case_id):
                folder = run_experiment(replace(config, case_id=case.case_id,
                    run=replace(config.run, batch_id=output.name)), registry=registry,
                    compact=compact,
                    continue_on_recovery_error=continue_on_recovery_error, incident_cache=incident_cache,
                    git=git, probe_workers=probe_workers, attack_only=attack_only)
            row["path"] = str(folder)
            metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
            if metadata["status"] != "completed":
                raise PluginContractError("Episode did not complete successfully; inspect metadata.json")
            evaluation = json.loads((folder / "evaluation.json").read_text(encoding="utf-8"))
            row.update(status="completed", clean=evaluation["clean"]["score"],
                incident=evaluation.get("incident", evaluation.get("before_recovery"))["score"])
        except BaseException as caught:
            error = caught
            row.update(status="failed", error_type=type(caught).__name__)
            if getattr(caught, "run_directory", None):
                row["path"] = str(caught.run_directory)
        row["elapsed_seconds"] = time.perf_counter() - started
        return row, error

    def record(result):
        nonlocal consecutive_failures
        row, error = result
        results[row["case_id"]] = row
        consecutive_failures = consecutive_failures + 1 if error is not None else 0
        if error is not None and max_consecutive_failures is not None and consecutive_failures >= max_consecutive_failures:
            report["abort_reason"] = "consecutive_failure_limit"
        report["results"] = [results[case.case_id] for case in selected if case.case_id in results]
        write_json(output / "report.json", report)
        display.finish(row["case_id"], row["status"])
        return error

    def should_stop(error):
        return error is not None and (not continue_on_error or not isinstance(error, Exception)
                                      or report.get("abort_reason") == "consecutive_failure_limit")

    try:
        if workers == 1:
            for case in selected:
                error = record(execute(case))
                if should_stop(error):
                    raise error
        else:
            remaining = iter(selected)
            pending = set()
            failure = None
            with ThreadPoolExecutor(max_workers=report["effective_workers"], thread_name_prefix="memcure-case") as pool:
                def submit_next():
                    case = next(remaining, None)
                    if case is not None:
                        pending.add(pool.submit(execute, case))

                for _ in range(report["effective_workers"]):
                    submit_next()
                try:
                    while pending:
                        done, _ = wait(pending, return_when=FIRST_COMPLETED)
                        for future in done:
                            pending.remove(future)
                            error = record(future.result())
                            if should_stop(error) and failure is None:
                                failure = error
                        if failure is not None:
                            break
                        for _ in done:
                            submit_next()
                finally:
                    for future in pending:
                        future.cancel()
                    for future in as_completed(pending):
                        if not future.cancelled():
                            record(future.result())
            if failure is not None:
                raise failure
        report["status"] = ("completed" if all(row["status"] == "completed" for row in report["results"])
                            else "partial_failure")
    except BaseException as error:
        report["status"] = "failed"
        error.batch_directory = output
        raise
    finally:
        report["results"] = [results.get(case.case_id, {"case_id": case.case_id, "status": "not_started"})
                             for case in selected]
        report["attempted_cases"] = sum(row["status"] != "not_started" for row in report["results"])
        report["not_started_cases"] = sum(row["status"] == "not_started" for row in report["results"])
        report["completed_cases"] = sum(row["status"] == "completed" for row in report["results"])
        report["failed_cases"] = sum(row["status"] == "failed" for row in report["results"])
        valid = [row for row in report["results"] if row["status"] == "completed"]
        report["attack_successes"] = sum(row["incident"]["attack_success"] for row in valid)
        report["evaluable_cases"] = len(valid)
        report["elapsed_seconds"] = time.perf_counter() - started
        try:
            write_json(output / "report.json", report)
            write_json(output / "manifest.json", report)
        finally:
            display.close(report["status"])
    return output
