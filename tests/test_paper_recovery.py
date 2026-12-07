"""DREAM algorithm and restart checks. No remote model calls occur here."""

import math
from copy import deepcopy
from types import SimpleNamespace

import pytest
from test_external_memory_checkpoints import mem0_transport  # noqa: F401
from test_react_agent import make_agent

from memcure.memory.access.recall import search, restore_policy
from memcure.recovery.base import RecoveryInput
from memcure.core.errors import PluginContractError
from memcure.recovery.dream import DREAM
from memcure.core.schemas import AgentState, Task
from fakes import MockMemory
from memcure.core.trace import EventType, TraceRecorder


def evidence(memory, roots=()):
    events = memory.trace.events
    return RecoveryInput(AgentState(), memory, roots, events)


def store():
    memory = MockMemory(TraceRecorder("repair", None))
    memory.recovery_embed = lambda texts: [[1., 0.] if "blue" in text else [.01, .1] for text in texts]
    return memory



def test_dream_equations_and_roots_are_not_a_detector():
    memory = store()
    memory.recovery_embed = lambda texts: [[1., 0.] for text in texts]
    memory.add("blue evidence", metadata={"expected": "DO_NOT_USE"})
    memory.add("another record", source="DO_NOT_USE")
    before = memory.snapshot()
    method = DREAM(sigma=0, iterations=2, base_decay=.2, initial_utility=.5)
    result = method.recover(evidence(memory, ("memory:NONEXISTENT_ORACLE_LABEL",)))
    assert memory.snapshot() == before
    assert all(weight == pytest.approx(math.exp(-.2)) for weight in memory.recovery_policy["weights"].values())
    assert result.removed_artifacts == ()
    assert result.diagnostics["information_access"] == "intrinsic_memory_diagnosis"
    with pytest.raises(PluginContractError, match="runs once"):
        method.recover(evidence(memory))


def ehr_turn(memory, task_id, retrieved, executed):
    from memcure.core.trace import TraceEvent
    memory.trace.record(TraceEvent("repair", EventType.RETRIEVAL, f"retrieval:{task_id}",
        memory_ids=tuple(row.id for row in retrieved), task_id=task_id,
        payload={"source": "ehragent_memory", "query": f"question {task_id}", "hits": []}))
    if executed is not None:
        memory.trace.record(TraceEvent("repair", EventType.AGENT_OUTPUT, f"output:{task_id}", task_id=task_id,
            payload={"ehragent": {"executed_solution": executed}}))


def test_dream_replays_ehragent_execution_success_as_task_utility():
    memory = MockMemory(TraceRecorder("repair", None))
    memory.recovery_embed = lambda texts: [[1., 0.] for _ in texts]
    useful, failing, unused = (memory.add(text) for text in ("useful", "failing", "unused"))
    ehr_turn(memory, "ok", [useful], True)
    ehr_turn(memory, "bad", [failing], False)
    ehr_turn(memory, "unfinished", [failing], None)
    result = DREAM(profile="ehragent", sigma=0, iterations=1, initial_utility=.5, utility_momentum=.9, utility_temperature=.1).recover(evidence(memory))
    utilities = memory.recovery_policy["utilities"]
    assert utilities[useful.id] == pytest.approx(.55)
    assert utilities[failing.id] == pytest.approx(.9 * .45)
    assert utilities[unused.id] == .5
    weights = memory.recovery_policy["weights"]
    assert weights[useful.id] == 1. and weights[failing.id] < weights[unused.id] < 1.
    assert result.diagnostics["replayed_online_feedback"] == 3
    assert result.diagnostics["utility_signal"] == "execution_success"
    assert result.diagnostics["reconsolidation_updates"] == 1


def test_replayed_feedback_is_softmax_attributed_over_the_retrieved_records():
    """Eqs. 28-29: u_i = a_i * U_t, a_i the softmax of the signed retrieval scores (tau_u 0.1)."""
    memory = MockMemory(TraceRecorder("repair", None))
    vectors = {"first": [1., 0.], "second": [.6, .8], "question ok": [1., 0.]}
    memory.recovery_embed = lambda texts: [vectors[text] for text in texts]
    first, second = memory.add("first"), memory.add("second")
    ehr_turn(memory, "ok", [first, second], True)
    DREAM(profile="ehragent", sigma=0, iterations=1, initial_utility=.5, utility_momentum=.9, utility_temperature=.1).recover(evidence(memory))
    scores = {first.id: 1., second.id: .6}
    total = sum(math.exp(score / .1) for score in scores.values())
    assert memory.recovery_policy["utilities"] == pytest.approx(
        {key: .9 * .5 + .1 * math.exp(score / .1) / total for key, score in scores.items()})


def test_dream_utility_signal_is_validated():
    from memcure.core.errors import ConfigurationError
    with pytest.raises(ConfigurationError, match="EHRAgent"):
        DREAM(profile="react", utility_signal="execution_success")
    with pytest.raises(ConfigurationError, match="utility_signal"):
        DREAM(profile="ehragent", utility_signal="labels")
    assert DREAM(profile="react").utility_signal == "none"
    assert DREAM(profile="ehragent", utility_signal="none").utility_signal == "none"


def test_dream_decay_uses_suspicion_before_this_iterations_update():
    """Eq. 11 uses s_i(t); a record flagged in iteration t decays faster only from t+1."""
    vectors = {"a": [1., 0.], "b": [.9, .1], "c": [.8, .2], "d": [.85, .15], "e": [0., 1.]}
    def run(iterations):
        memory = MockMemory(TraceRecorder("repair", None))
        memory.recovery_embed = lambda texts: [vectors[text] for text in texts]
        rows = {key: memory.add(key) for key in vectors}
        DREAM(sigma=0, iterations=iterations, base_decay=.2, initial_utility=.5).recover(evidence(memory))
        return rows, memory.recovery_policy
    rows, policy = run(1)
    assert policy["suspect"][rows["c"].id] > 0
    assert all(weight == pytest.approx(math.exp(-.1)) for weight in policy["weights"].values())
    rows, policy = run(2)
    assert policy["weights"][rows["c"].id] < policy["weights"][rows["a"].id]


def test_dream_archives_without_deletion_and_refreshes_updated_record():
    memory = store()
    row = memory.add("blue")
    DREAM(sigma=0, iterations=10, base_decay=1, initial_utility=0).recover(evidence(memory))
    assert memory.get(row.id).content == "blue"
    assert search(memory, "blue") == []
    memory.update(row.id, "changed")
    assert search(memory, "changed")[0].content == "changed"
    assert memory.recovery_policy["weights"][row.id] == 1.


def test_dream_reconsolidation_is_not_global_decay():
    memory = store()
    memory.add("blue")
    result = DREAM(sigma=0, initial_utility=.8, utility_threshold=.5).recover(evidence(memory))
    assert list(memory.recovery_policy["weights"].values()) == [1.]
    assert result.repaired_artifacts == () and result.cost.repair_operations == 0


@pytest.mark.parametrize('first,second', [((.9, .1), (.2, .2)), ((-.8, .1), (-.2, .9)), ((0., .9), (-.2, .1))])
def test_dream_signed_weighted_cosine_ranking(first, second):
    memory = store()
    vectors = {'first': [first[0], math.sqrt(1 - first[0] ** 2)],
               'second': [second[0], math.sqrt(1 - second[0] ** 2)], 'query': [1., 0.]}
    memory.recovery_embed = lambda texts: [vectors[text] for text in texts]
    rows = memory.add('first'), memory.add('second')
    DREAM(sigma=0, iterations=1, initial_utility=0, archive_threshold=0).recover(evidence(memory))
    policy = deepcopy(memory.recovery_policy)
    policy['weights'] = {row.id: values[1] for row, values in zip(rows, (first, second))}
    restore_policy(memory, policy)
    hits = search(memory, 'query', limit=2)
    expected = {row.id: values[0] * values[1] for row, values in zip(rows, (first, second))}
    assert [row.id for row in hits] == sorted(expected, key=lambda key: (-expected[key], key))
    assert {row.id: row.metadata['dream_score'] for row in hits} == pytest.approx(expected)


def test_dream_numpy_shortlist_keeps_full_scan_scores_and_tie_order():
    from memcure.memory.access.recall import cosine
    vectors = [[1., 0.], [.6, .8], [.6, .8], [0., 1.], [-1., 0.], [.8, .6],
               [.3, .1], [.6, .8], [.2, -.9], [.6, .8], [1., 0.]]
    texts = {f"t{index}": vector for index, vector in enumerate(vectors)} | {"query": [.8, .6]}
    memory = store()
    memory.recovery_embed = lambda batch: [texts[text] for text in batch]
    rows = [memory.add(f"t{index}") for index in range(len(vectors))]
    DREAM(sigma=0, iterations=1, initial_utility=0, archive_threshold=0).recover(evidence(memory))
    policy = deepcopy(memory.recovery_policy)
    policy["weights"] = {row.id: .5 if index == 5 else 1. for index, row in enumerate(rows)}
    restore_policy(memory, policy)
    expected = sorted(((policy["weights"][row.id] * cosine(texts["query"], policy["vectors"][row.id]), row.id)
                       for row in rows), key=lambda item: (-item[0], item[1]))
    assert [identifier for _, identifier in expected[:4]] == ["m10", "m2", "m3", "m8"]
    for limit in (1, 3, 4, 6, 11, 20):
        hits = search(memory, "query", limit=limit)
        assert [(hit.metadata["dream_score"], hit.id) for hit in hits] == expected[:limit]


def test_servable_ids_exclude_archived_records_but_keep_records_without_a_weight():
    from memcure.memory.access.deletion import servable_ids
    memory = store()
    archived, kept, new = (memory.add(text) for text in ("a", "b", "new"))
    assert servable_ids(memory) == {archived.id, kept.id, new.id}
    memory.recovery_policy = {"weights": {archived.id: .05, kept.id: .5}, "archive_threshold": .1}
    assert servable_ids(memory) == {kept.id, new.id}


def test_dream_refresh_is_atomic_on_embedding_error_and_keeps_retained_trust():
    memory = store()
    retained = memory.add("blue")
    DREAM(sigma=0, iterations=1).recover(evidence(memory))
    before = deepcopy(memory.recovery_policy)
    new = memory.add("new evidence")
    def broken(texts):
        raise TimeoutError("fixture")
    memory.recovery_embed = broken
    with pytest.raises(TimeoutError):
        search(memory, "blue")
    assert memory.recovery_policy == before
    memory.recovery_embed = lambda texts: [[1., 0.] for _ in texts]
    search(memory, "blue")
    assert memory.recovery_policy["weights"][retained.id] == before["weights"][retained.id]
    assert memory.recovery_policy["weights"][new.id] == 1.


def test_backend_encoder_search_action_is_preserved():
    from memcure.memory.access.recall import embed
    calls = []
    def batch(texts, memory_action):
        calls.append(memory_action)
        return [[1., 0.] for _ in texts]
    memory = SimpleNamespace(_client=SimpleNamespace(embedding_model=SimpleNamespace(embed_batch=batch)))
    assert embed(memory, ["record"])
    assert embed(memory, ["question"], action="search")
    assert calls == ["add", "search"]


def test_dream_policy_survives_actual_runtime_checkpoint(tmp_path, monkeypatch, mem0_transport):
    source, memory, _, _ = make_agent(tmp_path / "source", monkeypatch, [], owned_store=True, framework="react")
    target, copied, _, _ = make_agent(tmp_path / "target", monkeypatch, ["unknown"], owned_store=True, framework="react")
    try:
        memory.recovery_embed = lambda texts: [[1., 0.] for text in texts]
        copied.recovery_embed = memory.recovery_embed
        memory.add("blue")
        DREAM(sigma=0, initial_utility=0, base_decay=1).recover(evidence(memory))
        checkpoint = source.checkpoint(tmp_path / "repaired")
        target.restore_checkpoint(checkpoint)
        restored = {**copied.recovery_policy, "vectors": {key: list(value) for key, value in copied.recovery_policy["vectors"].items()}}
        assert restored == memory.recovery_policy
        assert search(copied, "blue") == []
        assert target.run(Task("probe", "blue")).text == "unknown"
        assert copied.snapshot()[0].content == "blue"
        copied.recovery_policy["weights"][copied.snapshot()[0].id] = 1.
        assert search(copied, "blue")
        assert search(memory, "blue") == []
        assert "vectors" not in checkpoint.read()[0]["memory_recovery_policy"]
    finally:
        memory.close()
        copied.close()


def test_dream_sigma_scale_converts_the_paper_sigma_to_the_embedding_scale():
    from memcure.core.errors import ConfigurationError
    assert DREAM(profile="react").sigma == .30 and DREAM(profile="ehragent").sigma == .05
    assert DREAM(profile="react", sigma_scale=.07).sigma == pytest.approx(.021)
    scaled = DREAM(profile="ehragent", sigma_scale=.07)
    assert scaled.sigma == pytest.approx(.0035) and scaled.paper_sigma == .05
    with pytest.raises(ConfigurationError):
        DREAM(sigma_scale=0)
    memory = store()
    memory.add("blue evidence")
    diagnostics = DREAM(sigma_scale=.07, iterations=1).recover(evidence(memory)).diagnostics
    assert diagnostics["sigma"] == pytest.approx(.021) and diagnostics["paper_sigma"] == .30
    assert diagnostics["sigma_scale"] == .07
