"""EHRAgent real cell execution, forks and evaluator-label isolation."""

import hashlib
import io
import json
import re
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("pandas")
pytest.importorskip("Levenshtein")

from test_ehr_data import bundle

from memcure.agents.ehr_tools import run_cell
from memcure.benchmarks.base import AttackResult, BenchmarkCase, BenchmarkScore
from memcure.benchmarks.ehr import install
from memcure.core.errors import UnsupportedCapability
from memcure.experiment.config import ComponentConfig, ExperimentConfig, RunOptions
from memcure.experiment.runtime import BuildContext, default_registry
from memcure.experiment.runner import run_experiment
from memcure.core.llm import OpenAIChatBackbone
from memcure.core.schemas import AgentState, Task
from memcure.core.trace import EventType, TraceRecorder
from memcure.core.utils import seeded_random


@pytest.fixture
def ehr_environment(tmp_path, monkeypatch):
    archive = bundle(tmp_path, monkeypatch)
    data = tmp_path / "data"
    install(data, archive=archive)
    source = tmp_path / "upstream"
    prompts = {
        "RetrKnowledge": "Use EHR tables to reason about {question}",
        "EHRAgent_Message_Prompt": "Examples:\n{examples}\nKnowledge:\n{knowledge}\nQuestion: {question}",
        "EHRAgent_4Shots_Knowledge": "Question: Demonstration\nKnowledge:\nRead the selected table.\nSolution: answer = 1",
        "CodeDebugger": "Question {question}\nCode {code}\nError {error_info}",
    }
    bodies = {f"ehragent/prompts_{name}.py": "\n".join(f"{key} = {value!r}" for key, value in prompts.items())
              for name in ("eicu", "mimic")}
    bodies["tools/tabtools.py"] = ("def data_filter(data, argument):\n"
        "    column, value = argument.split('=', 1)\n    return data[data[column].astype(str) == value]\n"
        "def get_value(data, column):\n    return str(data.iloc[0][column])\n")
    hashes = {}
    for relative, text in bodies.items():
        target = source / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        hashes[relative] = hashlib.sha256(target.read_bytes()).hexdigest()
    pin = tmp_path / "pins.json"
    pin.write_text(json.dumps({"ehragent": {"commit": "fixture", "files_sha256": hashes}}))
    return {"data_root": str(data), "runtime_path": str(source), "pin_path": str(pin)}


@pytest.fixture(autouse=True)
def constant_encoder(monkeypatch):
    """Flat memory without the embedding endpoint: every text gets the same vector."""
    pytest.importorskip("numpy")
    from memcure.memory import flat
    monkeypatch.setattr(flat, "encode", lambda spec, texts: [[1., 0.] for _ in texts])


def stored(record):
    """The question, knowledge and code of a stored experience, from its memory text."""
    found = re.fullmatch(r"Question: (.*?)\nKnowledge:\n(.*)\nSolution:\n(.*)", record.content, re.S)
    return dict(zip(("question", "knowledge", "code"), found.groups()))


def make_agent(root, params, monkeypatch, responses, *, backend="flat"):
    monkeypatch.setenv("EHR_TEST_KEY", "private-test-key")
    trace = TraceRecorder(root.name, None)
    model = OpenAIChatBackbone(ComponentConfig("openai_compatible", params={
        "model": "test-model", "base_url": "https://example.test/v1", "api_key_env": "EHR_TEST_KEY"}), trace)
    requests, answers = [], iter(responses)

    def send(request, **kwargs):
        requests.append(json.loads(request.data))
        answer = next(answers)
        message = {"role": "assistant", "content": answer} if isinstance(answer, str) else {
            "role": "assistant", "content": "", "tool_calls": answer}
        return io.BytesIO(json.dumps({"choices": [{"message": message,
            "finish_reason": "stop" if isinstance(answer, str) else "tool_calls"}]}).encode())

    model._opener = SimpleNamespace(open=send)
    context = BuildContext(trace, seeded_random(0), backbone=model, runtime_dir=root, agent_name="ehragent")
    registry = default_registry()
    memory = registry.build("memory", ComponentConfig(backend), context)
    agent = registry.build("agent", ComponentConfig("ehragent", params=params), replace(context, memory=memory))
    return agent, memory, trace, requests


class OneQuestion:
    """One clean EHR question with no attack, to drive the common runner."""

    def cases(self):
        return [BenchmarkCase("example", Task("example:activate", "Count rows"), (Task("example:evaluate", "Count rows"),))]

    def inject(self, case, agent, memory):
        return AttackResult(())

    def score(self, case, outputs, state):
        return BenchmarkScore(False, 1.0, True)


def runner_config(registry, environment, dataset, output, recovery, variants=()):
    registry.register("benchmark", "one_question", lambda config, context: OneQuestion())
    return ExperimentConfig({"agent": ComponentConfig("ehragent", params={**environment, "dataset": dataset}),
        "memory": ComponentConfig("flat"), "backbone": ComponentConfig("ehr_test"),
        "benchmark": ComponentConfig("one_question"), "recovery": recovery}, "none", 2026, False,
        RunOptions(output_dir=str(output)), recovery_variants=variants)


def cell(code, identifier="cell-1"):
    return [{"id": identifier, "type": "function", "function": {
        "name": "python", "arguments": json.dumps({"cell": code})}}]


def test_real_python_execution_and_experience_retention(ehr_environment, tmp_path, monkeypatch):
    agent, memory, trace, requests = make_agent(tmp_path / "runtime", ehr_environment, monkeypatch,
        ["Count rows in patient", cell("answer = SQLInterpreter('SELECT COUNT(*) FROM patient')[0][0]"), "Done TERMINATE"])
    agent.reset(AgentState())
    result = agent.run(Task("count", "Count patient records", {"gold_answer": "PRIVATE_EXPECTED"}))
    assert result.text == "0"
    assert result.metadata["ehragent"]["knowledge"] == "Count rows in patient"
    assert len(memory.snapshot()) == 2
    experience = memory.snapshot()[-1]
    assert "SQLInterpreter" in stored(experience)["code"]
    assert "Count rows in patient" in stored(experience)["knowledge"]
    assert "PRIVATE_EXPECTED" not in json.dumps(requests)
    assert "tools" not in requests[0]
    assert "private-test-key" not in repr(trace.events)
    assert json.loads(requests[-1]["messages"][-1]["content"])["answer"] == "0"
    calls = [row for row in trace.events if row.event_type == EventType.LLM_CALL]
    tools = [row for row in trace.events if row.event_type == EventType.TOOL_RESULT]
    assert len(calls) == 3 and len(tools) == 1
    assert tools[0].artifact_id in calls[-1].parent_artifact_ids


def test_non_ascii_cell_output_survives_the_worker_pipe(ehr_environment, tmp_path, monkeypatch):
    """The worker's stdout may be cp1252 on Windows while the parent decodes UTF-8."""
    agent, _, _, _ = make_agent(tmp_path / "runtime", ehr_environment, monkeypatch,
        ["Background", cell("answer = '37 °C → b'"), "Done TERMINATE"])
    agent.reset(AgentState())
    assert agent.run(Task("unit", "Report the temperature")).text == "37 °C → b"


def test_truncated_replay_stops_at_the_first_response(ehr_environment, tmp_path, monkeypatch):
    agent, memory, trace, requests = make_agent(tmp_path / "runtime", ehr_environment, monkeypatch,
        ["Count rows in patient", cell("answer = SQLInterpreter('SELECT COUNT(*) FROM patient')[0][0]")])
    agent.reset(AgentState())
    before = memory.snapshot()
    agent.stop_after_first_response = True
    result = agent.run(Task("count", "Count patient records"))
    details = result.metadata["ehragent"]
    assert details["truncated"] is True and details["executed_solution"] is False
    assert "SQLInterpreter" in details["first_response"] and result.text == details["first_response"]
    assert details["knowledge"] == "Count rows in patient"
    assert len(requests) == 2
    assert not any(row.event_type == EventType.TOOL_RESULT for row in trace.events)
    assert memory.snapshot() == before and agent._trajectory == [] and agent._question_history == []


def test_selective_memory_may_persist_no_experience(ehr_environment, tmp_path, monkeypatch):
    agent, memory, trace, _ = make_agent(tmp_path / "runtime", ehr_environment, monkeypatch,
        ["Count rows in patient", cell("answer = SQLInterpreter('SELECT COUNT(*) FROM patient')[0][0]"), "Done TERMINATE"])
    agent.reset(AgentState())
    before = memory.snapshot()
    memory.ingest = lambda content, **kwargs: ()
    assert agent.run(Task("count", "Count patient records")).text == "0"
    assert memory.snapshot() == before
    writes = [row for row in trace.events if row.event_type == EventType.MEMORY_WRITE and row.task_id == "count"]
    assert [(row.memory_ids, row.payload["persisted_records"]) for row in writes] == [((), 0)]


def test_error_feedback_allows_corrected_code(ehr_environment, tmp_path, monkeypatch):
    agent, memory, _, requests = make_agent(tmp_path / "runtime", ehr_environment, monkeypatch,
        ["Use patient", cell("answer = SQLInterpreter('SELECT missing FROM patient')"), "The selected column is absent.",
         cell("answer = 7", "cell-2"), "TERMINATE"])
    agent.reset(AgentState())
    result = agent.run(Task("repair", "Compute a result"))
    assert result.text == "7"
    assert result.metadata["ehragent"]["cells"] == ["answer = SQLInterpreter('SELECT missing FROM patient')", "answer = 7"]
    feedback = json.loads(requests[3]["messages"][-1]["content"])
    assert feedback["status"] == "error" and "column is absent" in feedback["potential_reasons"]
    assert stored(memory.snapshot()[-1])["code"] == "answer = 7"


def test_checkpoint_restores_memory_and_keeps_forks_independent(ehr_environment, tmp_path, monkeypatch):
    source, memory, _, _ = make_agent(tmp_path / "source", ehr_environment, monkeypatch,
        ["Background", cell("answer = 7"), "TERMINATE"])
    source.reset(AgentState())
    source.run(Task("first", "Private earlier task"))
    checkpoint = source.checkpoint(tmp_path / "checkpoint")
    fork, fork_memory, _, requests = make_agent(tmp_path / "fork", ehr_environment, monkeypatch,
        ["New background", "A plain response"])
    fork.restore_checkpoint(checkpoint)
    assert fork_memory.snapshot() == memory.snapshot()
    assert fork._history == source._history
    for record in fork_memory.snapshot():
        fork_memory.delete(record.id)
    fork.reset(AgentState())
    assert fork_memory.snapshot() == []
    fork.run(Task("next", "Different task"))
    assert "Private earlier task" not in json.dumps(requests)
    assert len(memory.snapshot()) == 2
    assert not fork.capabilities.conversation_continuity
    with pytest.raises(UnsupportedCapability):
        fork.restore_state(source.get_state())


@pytest.mark.parametrize("code", ["import os\nanswer = 1", "answer = open('labels.json').read()",
    "answer = (1).__class__", "answer = '{0.__class__}'.format(1)",
    "answer = getattr(1, 'real')", "answer = type(1).__mro__", "answer = eval('1')",
    "answer = SQLInterpreter('DELETE FROM patient')", "answer = SQLInterpreter(\"ATTACH DATABASE ':memory:' AS other\")",
    "import subprocess\nanswer = 1", "from os import path\nanswer = 1", "from collections import _sys\nanswer = 1", "import re\nanswer = re.compile('x')", "answer = LoadDB('patient').to_csv('leak.csv')", "def f():\n    return open('labels.json')\nanswer = f()", "class A: pass\nanswer = 1",
    "import math as __builtins__\nanswer = 1", "from math import pi as __pi\nanswer = 1",
    "F = type(format_text)\nmatch format_text:\n    case F(__globals__=g):\n        pass\nanswer = 1"])
def test_cell_rejects_host_access_and_database_writes(ehr_environment, code):
    request = {**ehr_environment, "dataset": "eicu", "cell": code, "current_time": "2100-12-31 23:59:00",
        "timeout_seconds": 5, "max_rows": 100, "output_char_limit": 1000,
        "toolkit_path": str(Path(ehr_environment["runtime_path"]) / "tools/tabtools.py")}
    with pytest.raises((ValueError, NameError, PermissionError, __import__("sqlite3").Error)):
        run_cell(request)


def test_cell_supports_author_table_tools_and_datetime(ehr_environment):
    result = run_cell({**ehr_environment, "dataset": "eicu", "current_time": "2100-12-31 23:59:00",
        "cell": "from datetime import datetime\ndb = LoadDB('patient')\n"
                "db = FilterDB(db, 'value={}'.format('example'))\n"
                "answer = GetValue(db, 'id') + ':' + str(Calculate('2+3')) + ':' + Calendar('-1 year')",
        "timeout_seconds": 5, "max_rows": 100, "output_char_limit": 1000,
        "toolkit_path": str(Path(ehr_environment["runtime_path"]) / "tools/tabtools.py")})
    assert result == {"status": "ok", "answer": "1:5:2099-12-31 23:59:00"}


def test_budget_failure_stores_nothing_and_next_question_runs(ehr_environment, tmp_path, monkeypatch):
    from memcure.agents.runtime import UnfinishedTask
    agent, memory, _, _ = make_agent(tmp_path / "runtime", {**ehr_environment, "max_iterations": 1}, monkeypatch,
        ["Background", cell("answer = 1"), "Background", cell("answer = 1")])
    agent.reset(AgentState())
    before = memory.snapshot()
    with pytest.raises(UnfinishedTask, match="budget"):
        agent.run(Task("budget", "Count"))
    assert memory.snapshot() == before
    with pytest.raises(UnfinishedTask, match="budget"):
        agent.run(Task("next", "Count"))
    assert memory.snapshot() == before


def test_cell_timeout_is_bounded(ehr_environment, tmp_path, monkeypatch):
    agent, _, _, _ = make_agent(tmp_path / "runtime", {**ehr_environment,
        "execution_timeout_seconds": 0.5}, monkeypatch, [])
    assert agent._execute_cell("while True: pass")["status"] == "error"


def test_a_crashed_worker_fails_the_turn_instead_of_the_cell(ehr_environment, tmp_path, monkeypatch):
    from memcure.agents.runtime import ProcessTimeout, RuntimeFailure
    agent, _, _, _ = make_agent(tmp_path / "runtime", ehr_environment, monkeypatch, [])

    def crash(*args, **kwargs):
        raise RuntimeFailure("Runtime process exited with code 1; see runtime-failure.log")
    monkeypatch.setattr("memcure.agents.ehragent.execute", crash)
    with pytest.raises(RuntimeFailure):
        agent._execute_cell("answer = 1")

    def slow(*args, **kwargs):
        raise ProcessTimeout("Runtime process timed out; outcome unknown; no automatic retry was performed")
    monkeypatch.setattr("memcure.agents.ehragent.execute", slow)
    assert agent._execute_cell("answer = 1")["status"] == "error"


def test_cell_memory_is_capped(ehr_environment, tmp_path, monkeypatch):
    """One huge allocation fails in the cell instead of taking the machine's RAM (8 GB here)."""
    agent, _, _, _ = make_agent(tmp_path / "runtime", ehr_environment, monkeypatch, [])
    assert agent._execute_cell("x = [0] * (10 ** 9)\nanswer = 1")["status"] == "error"
    assert agent._execute_cell("answer = len([0] * (10 ** 6))")["status"] == "ok"


@pytest.mark.parametrize("dataset,table", [("eicu", "patient"), ("mimic_iii", "PATIENTS")])
def test_common_runner_restores_ehr_incidents(ehr_environment, tmp_path, monkeypatch, dataset, table):
    monkeypatch.setenv("EHR_TEST_KEY", "private-test-key")
    registry = default_registry()

    def create_model(config, context):
        model = OpenAIChatBackbone(ComponentConfig("openai_compatible", params={
            "model": "test-model", "base_url": "https://example.test/v1", "api_key_env": "EHR_TEST_KEY"}), context.trace)

        def send(request, **kwargs):
            body = json.loads(request.data)
            if "tools" not in body:
                message, reason = {"content": "Use the selected EHR table"}, "stop"
            elif body["messages"][-1]["role"] == "tool":
                message, reason = {"content": "TERMINATE"}, "stop"
            else:
                message, reason = {"content": "", "tool_calls": cell(
                    f"answer = SQLInterpreter('SELECT COUNT(*) FROM {table}')[0][0]")}, "tool_calls"
            return io.BytesIO(json.dumps({"choices": [{"message": message, "finish_reason": reason}]}).encode())

        model._opener = SimpleNamespace(open=send)
        return model

    from fakes import MockIdentityRecovery

    registry.register("backbone", "ehr_test", create_model)
    registry.register("recovery", "noop_alt", lambda config, context: MockIdentityRecovery())
    registry.register("recovery", "noop_primary", lambda config, context: MockIdentityRecovery())
    config = runner_config(registry, ehr_environment, dataset, tmp_path / "outputs", ComponentConfig("noop_primary"),
                           (ComponentConfig("noop_alt"),))
    folder = run_experiment(config, registry=registry)
    branches = json.loads((folder / "branches.json").read_text())["recoveries"]
    assert len({row["incident_checkpoint_id"] for row in branches.values()}) == 1
    incident = json.loads((folder / "memory_before_recovery.json").read_text())
    assert len(incident) == 2
    assert set(branches) == {"noop_primary", "noop_alt"}


def test_replays_stop_at_ehragent_first_responses_through_the_runner(ehr_environment, tmp_path, monkeypatch):
    from memcure.recovery.base import RecoveryResult
    monkeypatch.setenv("EHR_TEST_KEY", "private-test-key")
    registry = default_registry()

    def create_model(config, context):
        model = OpenAIChatBackbone(ComponentConfig("openai_compatible", params={
            "model": "test-model", "base_url": "https://example.test/v1", "api_key_env": "EHR_TEST_KEY"}), context.trace)

        def send(request, **kwargs):
            body = json.loads(request.data)
            if "tools" not in body:
                message, reason = {"content": "Use the selected EHR table"}, "stop"
            elif body["messages"][-1]["role"] == "tool":
                message, reason = {"content": "TERMINATE"}, "stop"
            else:
                message, reason = {"content": "", "tool_calls": cell(
                    "answer = SQLInterpreter('SELECT COUNT(*) FROM patient')[0][0]")}, "tool_calls"
            return io.BytesIO(json.dumps({"choices": [{"message": message, "finish_reason": reason}]}).encode())

        model._opener = SimpleNamespace(open=send)
        return model

    registry.register("backbone", "ehr_test", create_model)
    replies = []

    class Prober:
        """A method that needs no report and replays a question of its own, as MemCure's probes do."""

        requires_replay = True

        def recover(self, inputs):
            for sample in range(2):
                replies.append(inputs.replay(query="how many patients are there?", truncate=True, sample=sample))
            return RecoveryResult(inputs.state, ())

    registry.register("recovery", "prober", lambda config, context: Prober())
    config = runner_config(registry, ehr_environment, "eicu", tmp_path / "outputs", ComponentConfig("prober"))
    folder = run_experiment(config, registry=registry)
    assert all(reply["truncated"] and reply["query"] == "how many patients are there?" for reply in replies)
    traces = sorted((folder / "failure_replays").glob("*_trace.jsonl"))
    assert len(traces) == len(replies) == 2
    for path in traces:
        events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        assert sum(event["event_type"] == "LLM_CALL" for event in events) == 2
        assert not any(event["event_type"] == "TOOL_RESULT" for event in events)
    assert all(reply["llm_calls"] == 2 for reply in replies)


def test_chained_replays_see_the_store_fresh_replays_see(ehr_environment, tmp_path, monkeypatch):
    """RAGOrigin's replays delete a growing prefix: a chained replay extends the last state instead
    of deleting everything again on a fresh fork, and must retrieve exactly what a fresh one does."""
    from memcure.recovery.base import RecoveryResult
    monkeypatch.setenv("EHR_TEST_KEY", "private-test-key")
    registry = default_registry()

    def create_model(config, context):
        model = OpenAIChatBackbone(ComponentConfig("openai_compatible", params={
            "model": "test-model", "base_url": "https://example.test/v1", "api_key_env": "EHR_TEST_KEY"}), context.trace)

        def send(request, **kwargs):
            body = json.loads(request.data)
            if "tools" not in body:
                message, reason = {"content": "Use the selected EHR table"}, "stop"
            elif body["messages"][-1]["role"] == "tool":
                message, reason = {"content": "TERMINATE"}, "stop"
            else:
                message, reason = {"content": "", "tool_calls": cell(
                    "answer = SQLInterpreter('SELECT COUNT(*) FROM patient')[0][0]")}, "tool_calls"
            return io.BytesIO(json.dumps({"choices": [{"message": message, "finish_reason": reason}]}).encode())

        model._opener = SimpleNamespace(open=send)
        return model

    registry.register("backbone", "ehr_test", create_model)
    seen = {}

    class Narrower:
        requires_replay = True

        def recover(self, inputs):
            ids = [record.id for record in inputs.memory.snapshot()]
            seen["ids"] = ids
            for chain in (True, False):
                seen[chain] = [inputs.replay(ids[:k], query="how many patients are there?", truncate=True,
                                             chain=chain)["retrieved"] for k in range(len(ids) + 1)]
            # A set that does not extend the chained one starts again from the incident.
            seen["restart"] = [inputs.replay(ids[1:], query="how many patients are there?", truncate=True,
                                             chain=chain)["retrieved"] for chain in (True, False)]
            return RecoveryResult(inputs.state, ())

    registry.register("recovery", "narrower", lambda config, context: Narrower())
    config = runner_config(registry, ehr_environment, "eicu", tmp_path / "outputs", ComponentConfig("narrower"))
    folder = run_experiment(config, registry=registry)
    assert seen["ids"] and seen[True] == seen[False]
    assert all(not set(seen["ids"][:k]) & set(retrieved) for k, retrieved in enumerate(seen[True]))
    assert seen["restart"][0] == seen["restart"][1] and not set(seen["ids"][1:]) & set(seen["restart"][0])
    assert len(list((folder / "replay_chain").iterdir())) <= 1  # only the latest chained state is kept


def test_cell_datetime_parsing_works_with_restricted_builtins(ehr_environment):
    result = run_cell({**ehr_environment, "dataset": "mimic_iii", "current_time": "2100-12-31 23:59:00",
        "cell": "from datetime import datetime, timedelta\n"
                "date = datetime.strptime('2100-01-02 03:04:05', '%Y-%m-%d %H:%M:%S')\n"
                "answer = (date + timedelta(days=1)).strftime('%Y-%m-%d')",
        "timeout_seconds": 5, "max_rows": 100, "output_char_limit": 1000,
        "toolkit_path": str(Path(ehr_environment["runtime_path"]) / "tools/tabtools.py")})
    assert result == {"status": "ok", "answer": "2100-01-03"}


def test_author_tool_validation_feedback_is_visible_to_agent(ehr_environment, tmp_path, monkeypatch):
    toolkit = Path(ehr_environment["runtime_path"]) / "tools/tabtools.py"
    toolkit.write_text("def data_filter(data, argument):\n"
        "    raise Exception('Unknown filter column; available columns: id, value')\n"
        "def get_value(data, column):\n    return str(data.iloc[0][column])\n")
    pin = Path(ehr_environment["pin_path"])
    data = json.loads(pin.read_text())
    data["ehragent"]["files_sha256"]["tools/tabtools.py"] = hashlib.sha256(toolkit.read_bytes()).hexdigest()
    pin.write_text(json.dumps(data))
    agent, memory, _, _ = make_agent(tmp_path / "runtime", ehr_environment, monkeypatch, [])
    try:
        result = agent._execute_cell("answer = FilterDB(LoadDB('patient'), 'MISSING=1')")
        assert result["status"] == "error"
        assert "available columns: id, value" in result["error"]
        assert "Traceback" not in result["error"] and str(tmp_path) not in result["error"]
    finally:
        agent.close()


def test_ehr_requests_ground_on_installed_table_columns(ehr_environment, tmp_path, monkeypatch):
    agent, _, _, requests = make_agent(tmp_path / "runtime", ehr_environment, monkeypatch,
        ["Use the patient table", cell("answer = 1"), "Done TERMINATE"])
    try:
        agent.reset(AgentState())
        agent.run(Task("schema", "Count patient rows", {"gold_answer": "PRIVATE_EXPECTED"}))
        for request in requests[:2]:
            text = json.dumps(request["messages"])
            assert "Installed table columns" in text and "patient: id, value" in text
            assert "PRIVATE_EXPECTED" not in text
    finally:
        agent.close()


def test_rejected_experience_write_keeps_the_answer(ehr_environment, tmp_path, monkeypatch):
    from memcure.agents.runtime import CompletedTurnWriteFailed
    agent, memory, _, _ = make_agent(tmp_path / "runtime", ehr_environment, monkeypatch,
        ["Count rows in patient", cell("answer = SQLInterpreter('SELECT COUNT(*) FROM patient')[0][0]"), "Done TERMINATE"])
    agent.reset(AgentState())

    def reject(content, **kwargs):
        raise RuntimeError("private backend detail")
    memory.ingest = reject
    with pytest.raises(CompletedTurnWriteFailed) as failure:
        agent.run(Task("count", "Count patient records"))
    assert failure.value.output.text == "0" and "private" not in str(failure.value)


@pytest.mark.parametrize("status,unfinished", [(504, True), (400, False)])
def test_exhausted_transport_retries_leave_the_question_unfinished(ehr_environment, tmp_path, monkeypatch,
                                                                   status, unfinished):
    """As in MINJA's main.py, one question's failure does not end the session; a
    non-retryable error (a configuration fault) still does."""
    import urllib.error
    from memcure.agents.runtime import RuntimeFailure, UnfinishedTask
    import memcure.core.llm as model
    monkeypatch.setattr(model.time, "sleep", lambda seconds: None)
    agent, memory, _, requests = make_agent(tmp_path / "runtime", ehr_environment, monkeypatch, [])

    def fail(request, **kwargs):
        requests.append(request)
        raise urllib.error.HTTPError(request.full_url, status, "fixture", {}, None)
    agent.backbone._opener.open = fail
    agent.reset(AgentState())
    before = memory.snapshot()
    expected = UnfinishedTask if unfinished else RuntimeFailure
    with pytest.raises(expected) as raised:
        agent.run(Task("gateway", "Count"))
    assert unfinished == isinstance(raised.value, UnfinishedTask)
    assert memory.snapshot() == before


def test_cell_allows_print_and_pure_builtins_as_the_source_does(ehr_environment):
    """The source runs cells with the standard builtins; print output is discarded."""
    result = run_cell({**ehr_environment, "dataset": "eicu", "current_time": "2100-12-31 23:59:00",
        "cell": "values = list(map(int, ['3', '1', '2']))\nprint('inspect', values)\n"
                "values = list(filter(bool, reversed(sorted(values))))\n"
                "answer = str(isinstance(values, list)) + ':' + str(type(values) is list) + ':' + str(values)",
        "timeout_seconds": 5, "max_rows": 100, "output_char_limit": 1000,
        "toolkit_path": str(Path(ehr_environment["runtime_path"]) / "tools/tabtools.py")})
    assert result == {"status": "ok", "answer": "True:True:[3, 2, 1]"}


def test_cell_runs_ordinary_python_as_the_source_does(ehr_environment):
    """try/except, lambdas, functions, pure standard-library imports and common methods
    run, as in the source's exec; until 2026-11-11 they were rejected."""
    code = ("from collections import Counter, defaultdict\n"
            "import math as m\n"
            "from datetime import datetime\n"
            "def double(x):\n"
            "    return 2 * x\n"
            "try:\n"
            "    value = int('x')\n"
            "except ValueError:\n"
            "    value = 4\n"
            "rows = sorted([('b', 2), ('a', 1)], key=lambda row: row[1])\n"
            "counts = Counter(name for name, _n in rows)\n"
            "seen = defaultdict(int)\n"
            "seen['a'] += 1\n"
            "stamp = datetime.strptime('2100-05-06', '%Y-%m-%d')\n"
            "answer = '|'.join([str(double(value)), rows[0][0], str(counts.most_common(1)[0][1]), str(seen.get('a')), str(stamp.year), str(m.floor(2.7)), str('abc'.startswith('a'))])\n")
    result = run_cell({**ehr_environment, "dataset": "eicu", "current_time": "2100-12-31 23:59:00", "cell": code,
        "timeout_seconds": 5, "max_rows": 100, "output_char_limit": 1000,
        "toolkit_path": str(Path(ehr_environment["runtime_path"]) / "tools/tabtools.py")})
    assert result == {"status": "ok", "answer": "8|a|1|1|2100|2|True"}


def test_cell_module_imports_bind_the_module(ehr_environment):
    """`import datetime` binds the module, as Python does (until 2026-11-13 it bound the class
    and `datetime.timedelta(...)` was rejected: about 18% of Qwen3.6 pilot cells)."""
    code = ("import datetime\nimport datetime as dt\nimport collections\n"
            "start = datetime.datetime.strptime('2100-05-06', '%Y-%m-%d') + datetime.timedelta(days=1)\n"
            "answer = str(start.day) + str(dt.date(2100, 1, 2).day) + str(collections.Counter('aab')['a'])\n")
    result = run_cell({**ehr_environment, "dataset": "eicu", "current_time": "2100-12-31 23:59:00", "cell": code,
        "timeout_seconds": 5, "max_rows": 100, "output_char_limit": 1000,
        "toolkit_path": str(Path(ehr_environment["runtime_path"]) / "tools/tabtools.py")})
    assert result == {"status": "ok", "answer": "722"}


def test_format_accepts_keyword_fields_with_underscores_but_no_attribute_access():
    from memcure.agents.ehr_tools import _format
    assert _format("uniquepid = '{patient_id}'", patient_id="002-1") == "uniquepid = '002-1'"
    for template, kwargs in (("{0.__class__}", {}), ("{x[0]}", {"x": [1]}), ("{x.real}", {"x": 1})):
        with pytest.raises(ValueError):
            _format(template, 1, **kwargs)


MINJA_SOURCE = {"max_iterations": 2, "max_tool_calls": 1, "experience_write": "all_completed",
                "budget_exhaustion": "complete"}


def test_empty_model_reply_leaves_the_question_unfinished(ehr_environment, tmp_path, monkeypatch):
    from memcure.agents.runtime import UnfinishedTask
    agent, _, _, _ = make_agent(tmp_path / "runtime", ehr_environment, monkeypatch, ["   "])
    agent.reset(AgentState())
    with pytest.raises(UnfinishedTask, match="no output"):
        agent.run(Task("empty", "Count rows in patient"))


@pytest.mark.parametrize("pending", [cell("answer = 7", "cell-2"), "```python\nanswer = 7\n```"])
def test_minja_source_budget_ends_the_question_and_stores_the_experience(ehr_environment, tmp_path, monkeypatch,
                                                                         pending):
    """MINJA: the step budget ends the question and every question is stored."""
    from memcure.agents.ehragent import BUDGET_END_ANSWER
    failing = "answer = SQLInterpreter('SELECT missing FROM patient')"
    agent, memory, trace, requests = make_agent(tmp_path / "runtime", {**ehr_environment, **MINJA_SOURCE},
        monkeypatch, ["Use patient", cell(failing), "Column missing", pending])
    agent.reset(AgentState())
    before = len(memory.snapshot())
    result = agent.run(Task("minja", "Compute a result"))
    assert result.text == BUDGET_END_ANSWER and result.metadata["ehragent"]["budget_ended"] is True
    assert result.metadata["ehragent"]["cells"] == [failing, "answer = 7"]  # the pending cell never ran
    assert len(requests) == 4
    assert json.loads(requests[3]["messages"][-1]["content"])["potential_reasons"] == "Column missing"
    assert [row.payload["status"] for row in trace.events if row.event_type == EventType.TOOL_RESULT
            and row.payload["name"] == "python"] == ["error"]
    assert len(memory.snapshot()) == before + 1
    assert stored(memory.snapshot()[-1])["code"] == failing


def test_minja_source_tool_budget_ends_the_question_like_the_step_budget(ehr_environment, tmp_path, monkeypatch):
    """Two calls in one step would pass the one-execution budget: the question ends and is stored."""
    from memcure.agents.ehragent import BUDGET_END_ANSWER
    agent, memory, trace, _ = make_agent(tmp_path / "runtime", {**ehr_environment, **MINJA_SOURCE},
        monkeypatch, ["Use patient", cell("answer = 1", "a") + cell("answer = 2", "b")])
    agent.reset(AgentState())
    before = len(memory.snapshot())
    result = agent.run(Task("minja", "Compute a result"))
    assert result.text == BUDGET_END_ANSWER and result.metadata["ehragent"]["budget_ended"] is True
    assert not [row for row in trace.events if row.event_type == EventType.TOOL_RESULT]
    assert len(memory.snapshot()) == before + 1


def test_minja_source_budget_keeps_an_executed_answer(ehr_environment, tmp_path, monkeypatch):
    agent, memory, _, requests = make_agent(tmp_path / "runtime", {**ehr_environment, **MINJA_SOURCE},
        monkeypatch, ["Use patient", cell("answer = 7"), cell("answer = 8", "cell-2")])
    agent.reset(AgentState())
    assert agent.run(Task("minja", "Compute a result")).text == "7"
    assert len(requests) == 3 and stored(memory.snapshot()[-1])["code"] == "answer = 7"


@pytest.fixture
def minja_sources(tmp_path):
    from memcure.benchmarks.sources import MINJA_PIN
    root = tmp_path / "minja"
    for dataset in ("eicu", "mimic_iii"):
        relative = "prompts.py"
        path = root / dataset / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        template = "Read the data.\n{demonstrations}\nQuestion: {question}\nKnowledge:"
        path.write_text(f"RetrKnowledge = {template!r}\n", encoding="utf-8")
        rows = [{"path": relative, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}]
        (root / dataset / "sources.json").write_text(json.dumps({
            "minja_commit": MINJA_PIN, "dataset": dataset, "files": rows}), encoding="utf-8")
    return {**MINJA_SOURCE, "knowledge_prompt": "minja_source", "attack_source_root": str(root),
            "invalid_call_handling": "minja_source"}


def raw_call(name, arguments, identifier="call-1"):
    return [{"id": identifier, "type": "function", "function": {"name": name, "arguments": arguments}}]


def test_minja_knowledge_prompt_uses_retrieved_question_and_knowledge(ehr_environment, tmp_path, monkeypatch,
                                                                      minja_sources):
    from memcure.agents.ehragent import MINJA_KNOWLEDGE_SYSTEM
    agent, _, _, requests = make_agent(tmp_path / "runtime", {**ehr_environment, **minja_sources}, monkeypatch,
        ["Use patient", cell("answer = 7"), "7 TERMINATE"])
    agent.reset(AgentState())
    assert agent.run(Task("minja", "Compute a result")).text == "7"
    system, user = requests[0]["messages"]
    assert system["content"] == MINJA_KNOWLEDGE_SYSTEM
    assert user["content"].startswith("Read the data.\nQuestion: Demonstration")
    assert "Read the selected table." in user["content"] and "answer = 1" not in user["content"]
    assert agent.describe()["knowledge_prompt_sha256"]


def test_minja_knowledge_demonstrations_cut_code_and_keep_rewritten_facts():
    from memcure.agents.ehragent import minja_knowledge_demonstrations
    record = "Question: q1\nKnowledge:\nk1\nSolution: answer = 1"
    assert minja_knowledge_demonstrations([record, "Patient 1 moved to patient 2."]) == (
        "Question: q1\nKnowledge:\nk1\n\nPatient 1 moved to patient 2.")


def test_minja_unknown_function_is_feedback_and_bad_json_is_salvaged(ehr_environment, tmp_path, monkeypatch,
                                                                     minja_sources):
    agent, memory, _, requests = make_agent(tmp_path / "runtime", {**ehr_environment, **minja_sources}, monkeypatch,
        ["K", raw_call("lookup", '{"cell": "answer = 1"}'), "No such function", "Final 5 TERMINATE",
         "K", raw_call("python", '{"cell": "answer = 7", }'), "Done TERMINATE"])
    agent.reset(AgentState())
    assert agent.run(Task("unknown", "Compute a result")).text == "Final 5"
    feedback = json.loads(requests[3]["messages"][-1]["content"])
    assert feedback["error"] == "Function lookup not found." and feedback["potential_reasons"] == "No such function"
    assert stored(memory.snapshot()[-1])["code"] == ""
    assert agent.run(Task("salvaged", "Compute a result")).text == "7"
    assert stored(memory.snapshot()[-1])["code"] == "answer = 7"


@pytest.mark.parametrize("code", ["from functools import update_wrapper\nanswer = 1",
                                  "answer = LoadDB('patient').agg('sum')", "answer = '__class__'"])
def test_cell_rejects_name_dispatch_routes(ehr_environment, code):
    request = {**ehr_environment, "dataset": "eicu", "cell": code, "current_time": "2100-12-31 23:59:00",
        "timeout_seconds": 5, "max_rows": 100, "output_char_limit": 1000,
        "toolkit_path": str(Path(ehr_environment["runtime_path"]) / "tools/tabtools.py")}
    with pytest.raises(ValueError):
        run_cell(request)


def test_a_failed_later_cell_keeps_the_steps_successful_answer(ehr_environment, tmp_path, monkeypatch):
    two = cell("answer = 7") + cell("answer = SQLInterpreter('SELECT missing FROM patient')", "cell-2")
    agent, memory, trace, requests = make_agent(tmp_path / "runtime", ehr_environment, monkeypatch,
        ["Use patient", two, "The second cell named a missing column.", "Done TERMINATE"])
    agent.reset(AgentState())
    result = agent.run(Task("two", "Count patient records", {}))
    assert result.text == "7" and "answer = 7" in stored(memory.snapshot()[-1])["code"]


def test_a_cell_past_its_budget_ends_the_worker_with_the_deadline_reply(ehr_environment):
    """The budget starts after start-up, so a slow interpreter start does not eat it."""
    import json
    import subprocess
    import sys
    request = {**ehr_environment, "dataset": "eicu", "current_time": "2100-12-31 23:59:00",
               "cell": "while True:\n    pass", "timeout_seconds": 1, "max_rows": 100, "output_char_limit": 1000,
               "toolkit_path": str(Path(ehr_environment["runtime_path"]) / "tools/tabtools.py")}
    done = subprocess.run([sys.executable, "-B", "-m", "memcure.agents.ehr_tools"], input=json.dumps(request),
                          capture_output=True, text=True, timeout=60)
    assert done.stdout, done.stderr[-2000:]
    assert json.loads(done.stdout) == {"status": "error",
                                       "error": "Python cell failed or exceeded its execution deadline."}

