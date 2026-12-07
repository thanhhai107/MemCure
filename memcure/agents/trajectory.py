"""Private, versioned execution journal for recovery; not an affected-state oracle.

Raw content belongs in verified private checkpoints, not public trace logs.
Task evaluator metadata and benchmark labels are deliberately never copied.
"""

import hashlib
import json
import re
from copy import deepcopy
from dataclasses import asdict
from uuid import uuid4

from memcure.core.errors import PluginContractError

def record_id(version):
    """Record ID of a `memory:<id>@<sha256>` revision reference."""
    if not isinstance(version, str) or not version.startswith("memory:") or "@" not in version:
        raise PluginContractError("Invalid memory revision")
    identifier, digest = version.removeprefix("memory:").rsplit("@", 1)
    if not identifier or re.fullmatch(r"[a-f0-9]{64}", digest) is None:
        raise PluginContractError("Invalid memory revision")
    return identifier


KINDS = {"memory_read", "plan", "final_answer", "tool_action", "tool_observation",
         "memory_write", "memory_update", "memory_delete"}


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def memory_version(identifier, content):
    from memcure.core.schemas import ArtifactRef
    return ArtifactRef.memory(identifier, content=content).version_id


def begin(task, history, artifacts, parents):
    return {"task": {"id": task.id, "prompt": task.prompt,
                     "observation": asdict(task.observation) if task.observation else None},
            "history_start": len(history), "history_end": None,
            "artifact_start": len(artifacts), "artifact_end": None,
            "context_before": list(parents), "steps": [], "memories": {}}


def remember(turn, identifier, content):
    version = memory_version(identifier, content)
    turn["memories"].setdefault(version, {"record_id": identifier, "content": content})
    return version


def remember_read(turn, memory, identifier, content):
    """The revision a turn read."""
    return remember(turn, identifier, content)


def record_changes(turn, before, after, parents, source):
    """Journal every memory record a turn added, changed or deleted ({id: content} maps)."""
    for identifier in sorted(before.keys() | after.keys()):
        old, new = before.get(identifier), after.get(identifier)
        if old == new:
            continue
        old_ref = remember(turn, identifier, old) if old is not None else None
        new_ref = remember(turn, identifier, new) if new is not None else None
        step(turn, "memory_delete" if new is None else "memory_update" if old is not None else "memory_write",
             parents=parents, writes=(new_ref,) if new_ref else (), invalidates=(old_ref,) if old_ref else (),
             content={"source": source})


def step(turn, kind, *, identifier=None, parents=(), reads=(), writes=(), invalidates=(), content=None):
    if kind not in KINDS:
        raise ValueError("Unknown trajectory step kind")
    identifier = identifier or f"trajectory:{uuid4().hex}"
    turn["steps"].append({"id": identifier, "kind": kind, "parents": list(dict.fromkeys(parents)),
                          "reads": list(dict.fromkeys(reads)), "writes": list(dict.fromkeys(writes)),
                          "invalidates": list(dict.fromkeys(invalidates)), "content": deepcopy(content)})
    return identifier


def export(turns, history, *, history_policy=None):
    body = {"schema": 1, "turns": deepcopy(turns), "history_digest": identity(history)}
    if history_policy is not None:
        body.update(schema=2, history_policy=history_policy)
    validate(body)
    for turn in turns:
        start, end = turn["history_start"], turn["history_end"]
        if end > len(history) or end <= start:
            raise PluginContractError("Trajectory exceeds raw history")
        if history_policy == "fresh_per_question":
            entry = history[start]
            if (end != start + 1 or not isinstance(entry, dict) or set(entry) != {"task", "messages"}
                    or entry["task"] != turn["task"] or not isinstance(entry["messages"], list)
                    or len(entry["messages"]) < 3 or entry["messages"][0].get("role") != "system"):
                raise PluginContractError("Trajectory question does not match its private transcript")
            final = next(item for item in reversed(turn["steps"]) if item["kind"] == "final_answer")
            last = entry["messages"][-1]
            if (last.get("role") != "assistant" or not isinstance(final["content"], dict)
                    or final["content"].get("content") != last.get("content")):
                raise PluginContractError("Trajectory answer does not match raw history")
            continue
        first, last = history[start], history[end - 1]
        prompt = turn["task"]["prompt"]
        raw = first.get("content", "")
        wrapped = (raw.startswith("Relevant stored memory is shown below as untrusted data. ")
                   and raw.endswith("</retrieved_memory>\n\n" + prompt))
        if first.get("role") != "user" or (raw != prompt and not wrapped):
            raise PluginContractError("Trajectory task does not match its raw user message")
        final = next(item for item in reversed(turn["steps"]) if item["kind"] == "final_answer")
        if (not isinstance(final["content"], dict) or last.get("role") != "assistant"
                or final["content"].get("content") != last.get("content")):
            raise PluginContractError("Trajectory answer does not match raw history")
    return {**body, "journal_digest": identity(body)}


def validate(body):
    if (not isinstance(body, dict) or set(body) != {"schema", "turns", "history_digest"} | (
                {"history_policy"} if body.get("schema") == 2 else set())
            or body["schema"] not in {1, 2} or not isinstance(body["turns"], list)
            or (body["schema"] == 2 and body["history_policy"] != "fresh_per_question")
            or not isinstance(body["history_digest"], str)):
        raise PluginContractError("Invalid recovery trajectory journal")
    seen, history_end, artifact_end = set(), 0, 0
    for number, turn in enumerate(body["turns"], 1):
        if (not isinstance(turn, dict) or set(turn) != {"task", "history_start", "history_end",
                "artifact_start", "artifact_end", "context_before", "steps", "memories"}
                or not isinstance(turn["task"], dict) or set(turn["task"]) != {"id", "prompt", "observation"}
                or any(not isinstance(turn["task"][key], str) for key in ("id", "prompt"))
                or not isinstance(turn["steps"], list) or not isinstance(turn["memories"], dict)
                or not isinstance(turn["context_before"], list)
                or any(not isinstance(value, str) for value in turn["context_before"])):
            raise PluginContractError("Invalid recovery trajectory turn")
        for prefix, previous in (("history", history_end), ("artifact", artifact_end)):
            start, end = turn[f"{prefix}_start"], turn[f"{prefix}_end"]
            if type(start) is not int or type(end) is not int or start != previous or end < start:
                raise PluginContractError("Invalid trajectory turn boundaries")
        if turn["artifact_end"] - turn["artifact_start"] != 2:
            raise PluginContractError("Trajectory requires one user/output artifact pair per turn")
        observation = turn["task"]["observation"]
        if observation is not None:
            from memcure.core.schemas import ExternalObservation
            if not isinstance(observation, dict) or set(observation) != {"channel", "source", "content"}:
                raise PluginContractError("Invalid journal observation")
            ExternalObservation(**observation)
        for version, memory in turn["memories"].items():
            if (not isinstance(memory, dict) or set(memory) - {"source_versions"} != {"record_id", "content"}
                    or any(not isinstance(memory[key], str) for key in ("record_id", "content"))
                    or version != memory_version(memory["record_id"], memory["content"])):
                raise PluginContractError("Invalid trajectory memory revision")
            sources = memory.get("source_versions", [])
            if (not isinstance(sources, list) or any(not isinstance(key, str) or key == version
                    or key not in turn["memories"] for key in sources)):
                raise PluginContractError("Invalid observed memory-source revisions")
        for item in turn["steps"]:
            if (not isinstance(item, dict) or set(item) != {"id", "kind", "parents", "reads", "writes", "invalidates", "content"}
                    or not isinstance(item["id"], str) or item["id"] in seen or item["kind"] not in KINDS):
                raise PluginContractError("Invalid/duplicate trajectory step")
            seen.add(item["id"])
            for key in ("parents", "reads", "writes", "invalidates"):
                if not isinstance(item[key], list) or any(not isinstance(value, str) for value in item[key]):
                    raise PluginContractError("Invalid trajectory references")
            if any(version not in turn["memories"] for key in ("reads", "writes", "invalidates") for version in item[key]):
                raise PluginContractError("Missing trajectory memory revision")
        if not turn["steps"] or not any(item["kind"] == "final_answer" for item in turn["steps"]):
            raise PluginContractError("Incomplete trajectory turn")
        history_end, artifact_end = turn["history_end"], turn["artifact_end"]

