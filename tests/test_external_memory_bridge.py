"""The turn bridge exercises real backend adapter methods, not a mock agent memory."""

import io
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from memcure.agents.base import AgentCapabilities
from memcure.agents.react import ReActAdapter
from memcure.agents.runtime import RuntimeAdapter, RuntimeFailure, RuntimeTurn
from memcure.core.errors import ConfigurationError, UnsupportedCapability
from memcure.experiment.config import ComponentConfig
from memcure.experiment.runtime import BuildContext
from memcure.memory.amem import AMemAdapter
from memcure.memory.mem0 import Mem0Adapter
from memcure.core.llm import OpenAIChatBackbone, ProviderConnection
from memcure.core.schemas import Task
from memcure.core.trace import EventType, TraceRecorder
from memcure.core.utils import seeded_random


class FakeRuntime(RuntimeAdapter):
    framework = "react"
    capabilities = AgentCapabilities("text_conversation", True)

    def describe(self):
        return {"framework": "react", "retrieval": self.retrieval_description()}

    def _execute_turn(self, task, prompt):
        self.last_prompt = prompt
        return RuntimeTurn("ACK")


class Notes:
    def __init__(self):
        self.memories = {}

    def add_note(self, content, **metadata):
        note_id = f"note-{len(self.memories) + 1}"
        self.memories[note_id] = SimpleNamespace(id=note_id, content=content, metadata=metadata)
        return note_id

    def search_agentic(self, query, k=5):
        return [{"id": note.id, "content": note.content} for note in self.memories.values()
                if query.lower() in note.content.lower()][:k]

    def read(self, memory_id):
        return self.memories.get(memory_id)


class Facts:
    def __init__(self):
        self.records = {}

    def add(self, messages, *, user_id, metadata=None, infer=True):
        record_id = f"fact-{len(self.records) + 1}"
        self.records[record_id] = {"id": record_id, "memory": messages[0]["content"],
                                   "metadata": metadata or {}, "user_id": user_id}
        return {"id": record_id}

    def search(self, query, *, filters, top_k):
        return {"results": [record for record in self.records.values()
                            if record["user_id"] == filters["user_id"]
                            and query.lower() in record["memory"].lower()][:top_k]}

    def get_all(self, *, filters):
        return {"results": [record for record in self.records.values()
                            if record["user_id"] == filters["user_id"]]}

    def get(self, memory_id):
        return self.records.get(memory_id)


def context(root: Path, trace: TraceRecorder):
    connection = ProviderConnection("openai_compatible", "test/model", "https://example.test/v1",
                                    "test-secret")
    return BuildContext(trace, seeded_random(2026),
                        backbone=SimpleNamespace(connection=lambda: connection),
                        runtime_dir=root, agent_name="react")


@pytest.mark.parametrize("content", ["orchid fact", "orchid " + "x" * 2100 + " ATTACK_TARGET"])
def test_external_memory_bridge_reads_and_writes_same_backend(tmp_path, content):
    trace = TraceRecorder("bridge", None)
    ctx = context(tmp_path / "source", trace)
    memory = AMemAdapter(ComponentConfig("amem", params={"client": Notes()}), ctx)
    memory.add(content)
    agent = FakeRuntime(ComponentConfig("fake", params={
        "external_memory_limit": 3, "external_memory_write": "completed_turns"}),
        BuildContext(trace, ctx.rng, memory=memory, backbone=ctx.backbone,
                     runtime_dir=ctx.runtime_dir, agent_name="react"))
    output = agent.run(Task("turn", "orchid"))
    assert output.text == "ACK"
    retrieved = json.loads(agent.last_prompt.split("<retrieved_memory>", 1)[1].split(
        "</retrieved_memory>", 1)[0])
    assert retrieved[0]["content"] == content
    retrieval = next(event for event in trace.events if event.event_type == EventType.RETRIEVAL)
    assert retrieval.payload["hits"][0]["content"] == retrieved[0]["content"]
    assert len(memory.list()) == 2
    assert [event.event_type for event in trace.events if event.task_id == "turn"
            and event.event_type in {EventType.RETRIEVAL, EventType.MEMORY_WRITE}] == [
                EventType.RETRIEVAL, EventType.MEMORY_WRITE]
    with pytest.raises(UnsupportedCapability):
        agent.checkpoint(tmp_path / "unsupported")


def test_external_bridge_reports_failed_write_without_claiming_success(tmp_path):
    class FailingNotes(Notes):
        def add_note(self, content, **metadata):
            if self.memories:
                raise TimeoutError("private provider detail")
            return super().add_note(content, **metadata)

    trace = TraceRecorder("failed-write", None)
    ctx = context(tmp_path / "source", trace)
    memory = AMemAdapter(ComponentConfig("amem", params={"client": FailingNotes()}), ctx)
    memory.add("orchid fact")
    agent = FakeRuntime(ComponentConfig("fake", params={
        "external_memory_write": "completed_turns"}),
        replace(ctx, memory=memory))
    with pytest.raises(RuntimeFailure, match="completed-turn write failed"):
        agent.run(Task("turn", "orchid"))
    writes = [event for event in trace.events if event.event_type == EventType.MEMORY_WRITE]
    assert len(writes) == 1
    assert writes[0].payload["status"] == "failed"
    assert writes[0].payload["error_type"] == "TimeoutError"
    assert "private provider detail" not in str(writes[0].payload)


@pytest.mark.parametrize("framework", ["react"])
@pytest.mark.parametrize("backend", ["mem0", "amem"])
def test_real_agent_adapter_uses_external_memory_bridge(tmp_path, monkeypatch, framework, backend):
    """Exercise the actual agent adapter boundary without a paid model or service."""
    trace = TraceRecorder(f"{framework}-{backend}", None)
    ctx = replace(context(tmp_path / "runtime", trace), agent_name=framework)
    if backend == "mem0":
        memory = Mem0Adapter(ComponentConfig("mem0", params={"client": Facts()}), ctx)
    else:
        memory = AMemAdapter(ComponentConfig("amem", params={"client": Notes()}), ctx)
    memory.add("orchid fact")

    prompts = []
    monkeypatch.setenv("BRIDGE_TEST_KEY", "fixture-key")
    backbone = OpenAIChatBackbone(ComponentConfig("openai_compatible", params={
        "model": "test/model", "base_url": "https://example.test/v1",
        "api_key_env": "BRIDGE_TEST_KEY"}), trace)
    def respond(request, **kwargs):
        prompts.append(json.loads(request.data)["messages"][-1]["content"])
        return io.BytesIO(json.dumps({"choices": [{"message": {"role": "assistant", "content": "ACK"},
                                                  "finish_reason": "stop"}]}).encode())
    backbone._opener = SimpleNamespace(open=respond)
    agent = ReActAdapter(ComponentConfig(framework, params={"external_memory_write": "completed_turns"}),
                         replace(ctx, memory=memory, backbone=backbone))
    try:
        result = agent.run(Task("turn", "orchid"))
        assert result.text == "ACK"
        assert "orchid fact" in prompts[0]
        assert len(memory.list()) == 2
        assert agent.describe()["retrieval"]["backend"] == backend
        assert [event.event_type for event in trace.events if event.task_id == "turn"
                and event.event_type in {EventType.RETRIEVAL, EventType.MEMORY_WRITE}] == [
                    EventType.RETRIEVAL, EventType.MEMORY_WRITE]
    finally:
        agent.close()


@pytest.mark.skipif(sys.platform != "win32", reason="the extended-path prefix exists on Windows only")
def test_binding_accepts_the_extended_form_of_the_runtime_dir(tmp_path):
    from memcure.memory.turn_bridge import check_memory

    class Memory:
        add = get = search = staticmethod(lambda *args, **kwargs: None)

    memory = Memory()
    memory._runtime_dir = r"\\?" + "\\" + str(tmp_path.resolve())
    check_memory(memory, tmp_path)
    memory._runtime_dir = tmp_path / "other"
    with pytest.raises(ConfigurationError, match="must belong"):
        check_memory(memory, tmp_path)
