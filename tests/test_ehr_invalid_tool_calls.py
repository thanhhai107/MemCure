"""Malformed tool output must fail before execution with a payload-free reason."""

import json

import pytest
from test_ehr_agent import constant_encoder, ehr_environment, make_agent  # noqa: F401

from memcure.agents.runtime import RuntimeFailure
from memcure.core.schemas import AgentState, Task
from memcure.core.trace import EventType


@pytest.mark.parametrize("name,arguments,reason", [
    ("python", "{}", "argument_keys"),
    ("python", json.dumps({"code": "PRIVATE_CELL"}), "argument_keys"),
    ("python", json.dumps({"cell": ""}), "empty_cell"),
    ("python", json.dumps({"cell": 123}), "empty_cell"),
    ("other", json.dumps({"cell": "PRIVATE_CELL"}), "unexpected_function"),
    ("python", "[]", "arguments_not_object"),
    ("python", "{PRIVATE_INVALID_JSON", "invalid_json"),
])
def test_invalid_call_reports_structural_reason_without_executing(
        ehr_environment, tmp_path, monkeypatch, name, arguments, reason):
    calls = [{"id": "invalid-call", "type": "function", "function": {"name": name, "arguments": arguments}}]
    agent, _, trace, _ = make_agent(tmp_path / "owned", ehr_environment, monkeypatch, ["Background", calls])
    agent.reset(AgentState())
    with pytest.raises(RuntimeFailure) as caught:
        agent.run(Task("question", "Count patient rows"))
    assert reason in str(caught.value)
    assert "PRIVATE" not in str(caught.value)
    assert not any(e.event_type == EventType.TOOL_CALL for e in trace.events)
