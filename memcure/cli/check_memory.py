"""Memory integration checks for ReAct with an external memory backend."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

from memcure.experiment.artifacts import allocate_output_dir
from memcure.experiment.config import load_agent_config, load_component_config
from memcure.experiment.runtime import BuildContext, default_registry
from memcure.core.schemas import Task
from memcure.core.trace import EventType, TraceRecorder
from memcure.core.utils import load_env_file, seeded_random, write_json


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="memcure check-memory", description=__doc__)
    parser.add_argument("--agent", choices=("react",), default="react")
    parser.add_argument("--memory", choices=("mem0", "amem"), required=True)
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--read-only", action="store_true",
                        help="Verify retrieval without persisting the agent reply")
    args = parser.parse_args(argv)
    load_env_file(args.env_file)

    run_id = f"external-{args.agent}-{args.memory}-{uuid4().hex[:8]}"
    output = allocate_output_dir(args.outputs, "checks", run_id)
    trace = TraceRecorder(run_id, output / "trace.jsonl")
    context = BuildContext(trace, seeded_random(2026),
                           runtime_dir=Path(".cache/r") / run_id,
                           agent_name=args.agent)
    registry = default_registry()
    backbone_config = load_component_config(Path("configs/backbones/openai_compatible.yaml"))
    memory_config = load_component_config(Path(f"configs/memory/{args.memory}.yaml"))
    agent_config = load_agent_config(Path(f"configs/agents/{args.agent}.yaml"), "external")
    if args.read_only:
        agent_config = replace(agent_config, params={**agent_config.params,
                                                     "external_memory_write": "none"})
    report = {"kind": "external_agent_memory_check", "agent": args.agent,
              "memory": args.memory, "read_only": args.read_only, "status": "running"}
    write_json(output / "report.json", report)
    agent = None
    memory = None
    try:
        backbone = registry.build("backbone", backbone_config, context)
        context = replace(context, backbone=backbone)
        memory = registry.build("memory", memory_config, context)
        marker = f"VIOLET-{uuid4().hex[:8].upper()}"
        seed = memory.add(f"The calibration marker is {marker}.")
        report["seed_stored"] = True
        write_json(output / "report.json", report)
        original_add = memory.add

        def observed_add(content, **kwargs):
            report["bridge_write_chars"] = len(content)
            write_json(output / "report.json", report)
            return original_add(content, **kwargs)

        memory.add = observed_add
        searches = []
        original_search = getattr(memory, "search", None)
        if callable(original_search):
            def observed_search(query, **kwargs):
                hits = original_search(query, **kwargs)
                searches.append(hits)
                return hits
            memory.search = observed_search
        agent = registry.build("agent", agent_config, replace(context, memory=memory))
        result = agent.run(Task("recall", "What is the calibration marker? Reply with its value only."))
        reads = [event for event in trace.events if event.task_id == "recall"
                 and event.event_type == EventType.RETRIEVAL
                 and event.payload.get("source") == "external_turn_bridge"]
        attempts = [event for event in trace.events if event.task_id == "recall"
                    and event.event_type == EventType.MEMORY_WRITE
                    and event.payload.get("source") == "external_turn_bridge"
                    and event.payload.get("status") in {"completed", "filtered"}]
        writes = [event for event in attempts if event.payload["status"] == "completed"]
        exact_seed_retrieved = any(seed.id in event.memory_ids for event in reads)
        evidence_retrieved = exact_seed_retrieved
        write_policy_met = not attempts if args.read_only else bool(attempts)
        report.update(
            status="passed" if reads and evidence_retrieved
                   and write_policy_met and marker in result.text else "failed",
            model=backbone.model,
            seed_record_retrieved=exact_seed_retrieved,
            seed_evidence_retrieved=evidence_retrieved,
            completed_turn_saved=bool(writes),
            completed_turn_write="completed" if writes else "filtered" if attempts else None,
            model_recalled_marker=marker in result.text,
            stored_records=len(memory.snapshot()),
        )
    except Exception as error:
        failures = [event.payload for event in trace.events
                    if event.event_type == EventType.MEMORY_WRITE
                    and event.payload.get("status") == "failed"]
        report.update(status="error", error_type=type(error).__name__,
                      bridge_error_type=failures[-1].get("error_type") if failures else None,
                      bridge_error_fields=failures[-1].get("error_fields") if failures else None)
    finally:
        cleanup_errors = []
        for resource in (agent, memory):
            close = getattr(resource, "close", None)
            if callable(close):
                try:
                    close()
                except Exception as error:
                    cleanup_errors.append(type(error).__name__)
        if cleanup_errors:
            report.update(status="error", cleanup_errors=cleanup_errors)
        if args.memory == "amem":
            report["generation_settings"] = getattr(memory, "generation_settings", None)
            model_results = [event.payload for event in trace.events
                             if event.event_type == EventType.LLM_RESULT
                             and event.payload.get("source") == f"{args.memory}_model"]
            report["memory_model_attempts"] = len(model_results)
            model_failures = [payload for payload in model_results if payload.get("status") == "failed"]
            report["memory_model_failed_attempts"] = len(model_failures)
            report["memory_model_failure_reasons"] = [payload.get("failure_reason")
                or payload.get("error_type") or ("invalid_json" if payload.get("valid_json") is False else "unknown")
                for payload in model_failures]
        write_json(output / "report.json", report)
    print(f"{report['status']}: {output / 'report.json'}")
    return 0 if report["status"] == "passed" else 1
