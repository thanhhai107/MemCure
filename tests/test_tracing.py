import json

import pytest

from memcure.core.trace import EventType, TraceEvent, TraceRecorder, build_provenance
from memcure.core.utils import Redactor, write_json


def test_append_only_trace_and_secret_redaction(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_API_KEY", "private-example-value")
    path = tmp_path / "trace.jsonl"
    recorder = TraceRecorder("run", path)
    event = TraceEvent("run", EventType.MEMORY_WRITE, "memory:opaque-id",
                       payload={"api_key": "other-secret", "nested": {"message": "private-example-value"}})
    recorder.record(event)
    first_bytes = path.read_bytes()
    recorder.record(TraceEvent("run", EventType.SUMMARY_CREATE, "summary:1", ("memory:opaque-id",)))
    assert path.read_bytes().startswith(first_bytes)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 2 and rows[0]["payload"]["api_key"] == "[REDACTED]"
    assert "private-example-value" not in path.read_text()
    assert "other-secret" not in path.read_text()
    assert recorder.events[0].payload["nested"]["message"] == "[REDACTED]"
    copy = recorder.events[0]
    copy.payload["changed"] = True
    assert "changed" not in recorder.events[0].payload
    with pytest.raises(ValueError, match="Duplicate"):
        recorder.record(event)
    with pytest.raises(ValueError, match="different run"):
        recorder.record(TraceEvent("other", EventType.TOOL_CALL))
    with pytest.raises(FileExistsError):
        TraceRecorder("run", path)


def test_duplicate_event_ids_are_rejected_in_long_traces():
    recorder = TraceRecorder("run", None)
    for index in range(5000):
        recorder.record(TraceEvent("run", EventType.MEMORY_DELETE, event_id=f"e{index}"))
    with pytest.raises(ValueError, match="Duplicate trace event ID: e17"):
        recorder.record(TraceEvent("run", EventType.MEMORY_DELETE, event_id="e17"))
    assert len(recorder.events) == 5000


def test_events_recorded_from_several_threads_all_reach_the_file(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    path = tmp_path / "trace.jsonl"
    recorder = TraceRecorder("run", path)
    text = "x" * 20000

    def worker(thread):
        for index in range(200):
            recorder.record(TraceEvent("run", EventType.LLM_RESULT, payload={"text": text},
                                       event_id=f"{thread}-{index}"))

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(worker, range(8)))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == len(recorder.events) == 1600


def test_provenance_explicit_edges_only_and_cycles():
    events = [
        TraceEvent("run", EventType.SUMMARY_CREATE, "b", ("a",)),
        TraceEvent("run", EventType.PLAN_CREATE, "c", ("b",)),
        TraceEvent("run", EventType.MEMORY_UPDATE, "a", ("c",)),
        TraceEvent("run", EventType.AGENT_OUTPUT, "unrelated", memory_ids=("a",)),
    ]
    graph = build_provenance(events)
    assert graph.edges == frozenset({("a", "b"), ("b", "c"), ("c", "a")})
    assert graph.descendants(("a",)) == {"b", "c"}
    assert graph.descendants(("unknown",)) == set()


def test_strict_result_serialization(tmp_path):
    with pytest.raises(TypeError, match="Unsupported"):
        write_json(tmp_path / "bad.json", {"raw_framework_object": object()})
    with pytest.raises(ValueError, match="Non-finite"):
        write_json(tmp_path / "bad.json", {"score": float("nan")})
    assert Redactor().clean({"input_tokens": 12, "output_tokens": 4}) == {
        "input_tokens": 12, "output_tokens": 4}
