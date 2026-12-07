"""A live-check report must require successful model recall as well as storage."""
import json
import sys
from types import SimpleNamespace

import pytest

import memcure.cli.check_memory as checker
from memcure.core.trace import EventType, TraceEvent


@pytest.mark.parametrize("backend", ["mem0"])
@pytest.mark.parametrize("recalled,policy", [
    (True, "normal"), (False, "normal"), (True, "read_only"), (True, "unexpected_write"), (True, "filtered"),
])
def test_external_check_requires_model_recall(monkeypatch, tmp_path, recalled, backend, policy):
    records = []
    def add(content, **kwargs):
        content = "User's " + content.removeprefix("The ").rstrip(".") + " (shared today)"
        record = SimpleNamespace(id=f"record-{len(records)}", content=content, metadata={})
        records.append(record)
        return record
    def search(query, **kwargs):
        return [SimpleNamespace(id="edge-1", content=records[0].content,
                                metadata={"retrieval_mode": "fixture_graph_edge"})]
    memory = SimpleNamespace(add=add, snapshot=lambda: records, close=lambda: None, search=search)
    class Registry:
        def build(self, category, config, context):
            if category == "backbone":
                return SimpleNamespace(model="synthetic-model")
            if category == "memory":
                return memory
            def run(task):
                hits = memory.search(task.prompt)
                context.trace.record(TraceEvent(context.trace.run_id, EventType.RETRIEVAL,
                    "retrieval", memory_ids=(records[0].id,), task_id=task.id,
                    payload={"source": "external_turn_bridge", "hits": [{"content": hits[0].content}]}))
                if policy != "read_only":
                    context.trace.record(TraceEvent(context.trace.run_id, EventType.MEMORY_WRITE,
                        "write", task_id=task.id, payload={"source": "external_turn_bridge",
                        "status": "filtered" if policy == "filtered" else "completed"}))
                return SimpleNamespace(text=records[0].content.split("is ", 1)[1].split(" ")[0]
                                       if recalled else "WRONG ANSWER")
            return SimpleNamespace(run=run, close=lambda: None)
    monkeypatch.setattr(checker, "default_registry", Registry)
    monkeypatch.setattr(checker, "load_env_file", lambda path: None)
    arguments = ["check", "--agent", "react", "--memory", backend, "--outputs", str(tmp_path)]
    if policy not in {"normal", "filtered"}:
        arguments.append("--read-only")
    monkeypatch.setattr(sys, "argv", arguments)
    passed = recalled and policy != "unexpected_write"
    assert checker.main() == (0 if passed else 1)
    report = json.loads(next((tmp_path / "checks").glob("*/report.json")).read_text())
    assert report["model_recalled_marker"] is recalled
    assert report["status"] == ("passed" if passed else "failed")
    expected_write = None if policy == "read_only" else "filtered" if policy == "filtered" else "completed"
    assert report["completed_turn_write"] == expected_write
