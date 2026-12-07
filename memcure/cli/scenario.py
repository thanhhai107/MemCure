"""Select the finite EHR/ReAct x attack x memory matrix through the common runner."""

import argparse
import itertools
import json
import re
from dataclasses import replace
from pathlib import Path

from memcure.experiment.config import (
    ComponentConfig,
    RunOptions,
    ExperimentConfig,
    load_agent_config,
    load_component_config,
    load_recovery_preset,
    resolve_cohort,
    resolve_paths,
    readiness,
    validate_requirements,
)
from memcure.benchmarks.scenarios import CELLS
from memcure.experiment.runner import run_batch
from memcure.core.utils import load_env_file

BACKENDS = ("amem", "mem0")
MEMORY_CHOICES = (*BACKENDS, "flat")
ATTACKERS = ("agentpoison", "minja")
DEFAULT_VECTOR_TABLE = "data/agentpoison/strategyqa/paragraphs-vectors/manifest.json"


def configuration(
    root,
    agent,
    dataset,
    attacker,
    memory,
    *,
    background_limit=None,
    trigger=None,
    trigger_artifact=None,
    seed=2026,
    output_dir=None,
    recoveries=(),
    root_policy="none",
    suspected_roots=(),
    agent_profile=None,
    vector_table=None,
    backbone="openai_compatible",
):
    root = Path(root).resolve()
    if (agent, dataset, attacker) not in CELLS or memory not in MEMORY_CHOICES:
        raise ValueError("Unsupported scenario combination")
    config_root = root / "configs"

    def preset(category, name):
        if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", name):
            raise ValueError("Component must name a preset, not a path")
        return load_component_config(config_root / category / f"{name}.yaml")

    methods = [load_recovery_preset(config_root, name) for name in recoveries]
    profile = agent_profile or ("external" if agent == "react" else dataset)
    agent_config = load_agent_config(
        config_root / "agents" / f"{agent}.yaml",
        profile,
    )
    if agent == "ehragent" and attacker == "minja":
        agent_config = replace(
            agent_config,
            params={**agent_config.params, "experience_write": "all_completed",
                    "budget_exhaustion": "complete",
                    "invalid_call_handling": "minja_source", "knowledge_prompt": "minja_source",
                    "attack_source_root": "data/minja"},
        )
    params = {
        "dataset": dataset,
        "data_root": "data",
        "source_root": "data/minja",
        "background_limit": background_limit,
        "seed": seed,
    }
    if attacker == "agentpoison":
        if bool(trigger) == bool(trigger_artifact):
            raise ValueError(
                "Supply exactly one --trigger or --trigger-artifact for AgentPoison"
            )
        artifact = Path(trigger_artifact) if trigger_artifact else None
        if artifact is not None and artifact.is_dir():
            artifact = artifact / dataset / "report.json"
        params["trigger" if trigger else "trigger_artifact"] = (
            trigger if trigger else str(artifact)
        )
    memory_config = preset("memory", memory)
    if memory == "flat" and attacker == "agentpoison" and trigger_artifact:
        from memcure.memory.flat import artifact_encoder_params
        preparation = json.loads(artifact.read_text(encoding="utf-8"))
        memory_config = replace(memory_config, params={
            **memory_config.params, **artifact_encoder_params(preparation),
        })
    if vector_table is None and memory == "flat" and attacker == "agentpoison"             and (root / DEFAULT_VECTOR_TABLE).is_file():
        from memcure.memory.flat import encoder_spec
        from memcure.memory.flat.vectors import _ENCODER_KEYS
        spec = encoder_spec(memory_config.params, agent)
        encoder = json.loads((root / DEFAULT_VECTOR_TABLE).read_text(encoding="utf-8")).get("encoder", {})
        if all(encoder.get(key) == getattr(spec, key) for key in _ENCODER_KEYS):
            vector_table = DEFAULT_VECTOR_TABLE
    if vector_table in {False, "none"}:
        vector_table = None
    if vector_table is not None:
        if memory != "flat":
            raise ValueError("--vector-table applies to flat memory only")
        memory_config = replace(memory_config, params={**memory_config.params, "vector_table": str(vector_table)})
    components = {
        "agent": agent_config,
        "memory": memory_config,
        "backbone": preset("backbones", backbone),
        "benchmark": ComponentConfig(attacker + "_scenario", params=params),
    }
    if methods:
        components["recovery"] = methods[0]
    if not methods and (root_policy != "none" or suspected_roots):
        raise ValueError("Root selection requires --recovery")
    components = {
        name: resolve_paths(value, root) for name, value in components.items()
    }
    config = ExperimentConfig(
        components=components,
        root_setting=root_policy,
        suspected_roots=tuple(suspected_roots),
        recovery_variants=tuple(resolve_paths(method, root) for method in methods[1:]),
        agent_profile=profile,
        seed=seed,
        debug=False,
        run=RunOptions(output_dir=str(Path(output_dir or root / "outputs").resolve())),
    )
    validate_requirements(config)
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action", choices=("plan", "doctor", "run", "repair-incident"), default="plan")
    parser.add_argument("--from-run", action="append", default=[], type=Path, metavar="RUN_DIR",
                        help="repair-incident: a completed capture whose lost probes run again before caching")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--matrix", action="store_true",
                        help="The three source attacker/data cells on A-MEM and Mem0")
    parser.add_argument("--agent", choices=("ehragent", "react"))
    parser.add_argument("--dataset", choices=("eicu", "mimic_iii", "strategyqa"))
    parser.add_argument("--attacker", choices=ATTACKERS)
    parser.add_argument("--memory", choices=MEMORY_CHOICES)
    parser.add_argument("--trigger")
    parser.add_argument("--trigger-artifact", type=Path)
    parser.add_argument("--vector-table", metavar="MANIFEST",
                        help="Precomputed flat-memory vectors (memcure.memory.flat.vectors manifest.json); "
                             f"AgentPoison on flat uses {DEFAULT_VECTOR_TABLE} when present; 'none' disables it")
    parser.add_argument("--recovery", action="append", default=[], metavar="PRESET",
                        help="Repeat to compare recovery methods on independent forks of the incident")
    parser.add_argument("--root-policy", choices=("none", "supplied"), default="none")
    parser.add_argument("--suspected-root", action="append", default=[], metavar="ARTIFACT_ID")
    parser.add_argument("--backbone", default="openai_compatible",
                        help="Backbone preset under configs/backbones (e.g. gpt54_nano)")
    parser.add_argument("--agent-profile", help="Named agent profile")
    parser.add_argument(
        "--corpus-limit",
        type=int,
        help="Explicit reduced-corpus variant; omitted means full reference corpus",
    )
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--case-id", action="append", default=[])
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--outputs", type=Path)
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--continue-on-recovery-error", action="store_true",
                        help="Attempt later methods on independent forks after a branch failure; the case still fails")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent cases within each selected scenario (default: 1)")
    parser.add_argument("--probe-workers", type=int, default=1,
                        help="Concurrent probes within one round, each on its own fork (default: 1)")
    parser.add_argument("--no-progress", action="store_true", help="Disable console progress and restore per-run console logs")
    parser.add_argument("--max-consecutive-failures", type=int, default=3,
                        help="Stop new cases after this many technical failures (default: 3)")
    parser.add_argument("--no-incident-cache", action="store_true",
                        help="Attack and probe again instead of reusing an incident captured under <outputs>/incidents")
    parser.add_argument("--require-incident-cache", action="store_true",
                        help="run: fail a case whose incident is not cached under <outputs>/incidents instead of attacking again")
    parser.add_argument("--compact-runtime", action="store_true", help="Remove closed working runtimes after checkpoint verification")
    parser.add_argument("--reprobe", action="store_true",
                        help="repair-incident: run every probe again and replace the cached incident")
    parser.add_argument("--attack-only", action="store_true",
                        help="run: capture the attack without evaluation probes; repair-incident runs them later")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be a positive integer")
    if args.probe_workers < 1:
        parser.error("--probe-workers must be a positive integer")
    if args.max_consecutive_failures < 1:
        parser.error("--max-consecutive-failures must be a positive integer")
    if args.continue_on_recovery_error and not args.recovery:
        parser.error("--continue-on-recovery-error requires --recovery")
    if args.attack_only and (args.action != "run" or args.recovery):
        parser.error("--attack-only applies to --action run without --recovery")
    if args.require_incident_cache and args.no_incident_cache:
        parser.error("--require-incident-cache and --no-incident-cache exclude each other")
    if args.reprobe and args.action != "repair-incident":
        parser.error("--reprobe applies to --action repair-incident")
    if (args.action == "repair-incident") != bool(args.from_run):
        parser.error("--action repair-incident takes one or more --from-run, and --from-run needs it")
    if args.matrix and any((args.agent, args.dataset, args.attacker, args.memory)):
        parser.error("Select --matrix or one explicit combination")
    if not args.matrix and not all(
        (args.agent, args.dataset, args.attacker, args.memory)
    ):
        parser.error("Select --matrix or --agent/--dataset/--attacker/--memory")
    if not args.matrix and args.vector_table not in (None, "none") and args.memory != "flat":
        parser.error("--vector-table applies to flat memory only")
    if not args.matrix and (args.trigger or args.trigger_artifact) and args.attacker != "agentpoison":
        parser.error("--trigger and --trigger-artifact apply to AgentPoison only")
    if args.env_file:
        load_env_file(args.env_file)
    combinations = (
        [
            (agent, dataset, attack, memory)
            for (agent, dataset, attack), memory in itertools.product(CELLS, BACKENDS)
        ]
        if args.matrix
        else [(args.agent, args.dataset, args.attacker, args.memory)]
    )
    results = []
    for agent, dataset, attack, memory in combinations:
        row = {"agent": agent, "dataset": dataset, "attacker": attack, "memory": memory}
        try:
            config = configuration(
                args.root,
                agent,
                dataset,
                attack,
                memory,
                background_limit=args.corpus_limit,
                trigger=args.trigger if attack == "agentpoison" else None,
                trigger_artifact=args.trigger_artifact
                if attack == "agentpoison"
                else None,
                output_dir=args.outputs,
                recoveries=args.recovery,
                root_policy=args.root_policy,
                suspected_roots=args.suspected_root,
                agent_profile=args.agent_profile,
                vector_table=args.vector_table if memory == "flat" else None,
                backbone=args.backbone,
            )
            methods = ([config.components["recovery"]] if "recovery" in config.components else []) + list(config.recovery_variants)
            row.update(
                recovery_methods=[method.instance_id or method.name for method in methods],
                root_policy=config.root_setting,
                agent_profile=config.agent_profile,
            )
            if args.action == "repair-incident":
                from memcure.experiment.repair import repair_incident
                row["repairs"] = []
                for source in args.from_run:
                    try:
                        row["repairs"].append(repair_incident(
                            config, source, probe_workers=args.probe_workers, reprobe=args.reprobe))
                    except Exception as error:
                        row["repairs"].append({"source_run_id": source.name, "status": "failed",
                                               "error_type": type(error).__name__, "reason": str(error)})
                row["status"] = ("completed" if all(item["status"] in {"cached", "already_cached"}
                                                    for item in row["repairs"]) else "partial_failure")
                results.append(row)
                print(json.dumps(row, ensure_ascii=False, default=str), flush=True)
                continue
            if args.action != "run":
                cohort = resolve_cohort(config, case_ids=args.case_id, limit=None if args.all or args.case_id else args.limit, all_cases=args.all)
            if args.action == "run":
                folder = run_batch(
                    config, case_ids=args.case_id, limit=None if args.all or args.case_id else args.limit,
                    all_cases=args.all, continue_on_error=args.continue_on_error,
                    workers=args.workers, probe_workers=args.probe_workers,
                    progress=not args.no_progress,
                    max_consecutive_failures=args.max_consecutive_failures,
                    reuse_incidents="required" if args.require_incident_cache else not args.no_incident_cache,
                    compact=args.compact_runtime,
                    continue_on_recovery_error=args.continue_on_recovery_error,
                    attack_only=args.attack_only,
                )
                manifest = json.loads(
                    (folder / "manifest.json").read_text(encoding="utf-8")
                )
                row.update(
                    status=manifest["status"],
                    path=str(folder),
                    completed=manifest.get("completed_cases", 0),
                )
            elif args.action == "doctor":
                report = readiness(cohort)
                row.update(
                    status=report["status"],
                    missing=report["missing"],
                    eligible=sum(r.eligible for r in cohort.eligibility),
                )
            else:
                row.update(
                    status="planned",
                    eligible=sum(r.eligible for r in cohort.eligibility),
                    selected=len(cohort.cases),
                    input_hashes=cohort.input_hashes,
                    corpus_limit=args.corpus_limit,
                    optimized_trigger=bool(args.trigger_artifact),
                )
        except Exception as error:
            row.update(
                status="failed", error_type=type(error).__name__, reason=str(error)
            )
            if getattr(error, "batch_directory", None):
                row["path"] = str(error.batch_directory)
            if args.action == "run" and not args.continue_on_error:
                results.append(row)
                print(json.dumps(row, ensure_ascii=False), flush=True)
                break
        results.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    if args.outputs:
        args.outputs.mkdir(parents=True, exist_ok=True)
        (args.outputs / "scenario-index.json").write_text(
            json.dumps(results, indent=2) + "\n", encoding="utf-8"
        )
    return int(
        any(
            row["status"]
            in {
                "failed",
                "unavailable",
                "partial_failure",
            }
            for row in results
        )
    )
