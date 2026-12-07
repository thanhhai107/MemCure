"""Retrieval keys are revision-bound data, never evaluator or repair labels."""
import json
from copy import deepcopy

import pytest
from test_react_agent import make_agent, mem0_transport  # noqa: F401

from memcure.agents.trajectory import memory_version
from memcure.core.checkpoint import Checkpoint
from memcure.memory.access.keys import bind_retrieval_key, retrieval_keys
from memcure.memory.access.recall import restore_policy, search
from memcure.recovery.base import RecoveryInput
from memcure.recovery.dream import DREAM
from memcure.core.schemas import AgentState, Task
from fakes import MockMemory
from memcure.core.trace import TraceRecorder


def inputs(memory):
    return RecoveryInput(AgentState(), memory, (), ())


def store():
    memory = MockMemory(TraceRecorder('keys', None))
    seen = []
    def encoder(texts):
        seen.extend(texts)
        return [[1., 0.] if text == 'original question' else [0., 1.] for text in texts]
    memory.recovery_embed = encoder
    return memory, seen


def test_declared_query_is_embedded_while_full_memory_value_is_returned():
    memory, seen = store()
    row = memory.add('question and PRIVATE_SOLUTION_VALUE', metadata={'question': 'FORGED_QUERY', 'expected': 'PRIVATE_GOLD'})
    bind_retrieval_key(memory, row, 'original question')
    result = DREAM(sigma=0, iterations=1, initial_utility=1).recover(inputs(memory))
    assert seen == ['original question']
    assert memory.recovery_policy['schema'] == 3
    assert result.diagnostics['embedding_key_counts'] == {'declared_query': 1, 'ehr_question': 0, 'record_content': 0}
    hit, = search(memory, 'original question')
    assert hit.content == row.content and hit.metadata['dream_score'] == pytest.approx(1.)
    assert hit.metadata['dream_key_kind'] == 'declared_query'
    assert 'PRIVATE_GOLD' not in json.dumps(retrieval_keys(memory))


def test_ehr_codec_uses_question_not_solution_and_reports_unstructured_fallback():
    memory, seen = store()
    first = memory.add('Question: original question\nKnowledge:\nProcedure\nSolution:\nanswer = 7')
    memory.add('Question: original question\nKnowledge:\nAnother procedure\nSolution:\nanswer = 999')
    plain = memory.add('ordinary note', metadata={'question': 'FORGED_QUERY'})
    result = DREAM(profile='ehragent', sigma=0, iterations=1, initial_utility=1).recover(inputs(memory))
    assert seen.count('original question') == 2 and seen.count('ordinary note') == 1
    assert all('answer =' not in text and 'FORGED_QUERY' not in text for text in seen)
    assert result.diagnostics['embedding_key_counts'] == {'declared_query': 0, 'ehr_question': 2, 'record_content': 1}
    assert memory.recovery_policy['vectors'][first.id] == [1., 0.]
    assert memory.recovery_policy['vectors'][plain.id] == [0., 1.]


def test_a_new_key_is_embedded_atomically():
    memory, seen = store()
    row = memory.add('old full body')
    retained = memory.add('independent')
    DREAM(sigma=0, iterations=1).recover(inputs(memory))
    before = deepcopy(memory.recovery_policy)
    bind_retrieval_key(memory, row, 'original question')
    encoder = memory.recovery_embed
    def broken(texts):
        raise TimeoutError('fixture encoder failure')
    memory.recovery_embed = broken
    with pytest.raises(TimeoutError):
        search(memory, 'original question')
    assert memory.recovery_policy == before
    memory.recovery_embed = encoder
    seen.clear()
    hit, = search(memory, 'original question', limit=1)
    assert hit.id == row.id and seen == ['original question', 'original question']
    assert memory.recovery_policy['weights'][row.id] == 1.
    assert memory.recovery_policy['weights'][retained.id] == before['weights'][retained.id]
    assert memory.recovery_policy['key_revisions'][row.id] != before['key_revisions'][row.id]


def test_key_does_not_transfer_to_an_independent_overwrite_and_conflicts_fail():
    memory, seen = store()
    row = memory.add('first body')
    bind_retrieval_key(memory, row, 'original question')
    original = retrieval_keys(memory)
    with pytest.raises(ValueError, match='Conflicting'):
        bind_retrieval_key(memory, row, 'different question')
    assert retrieval_keys(memory) == original
    memory.update(row.id, 'independently overwritten body')
    DREAM(sigma=0, iterations=1).recover(inputs(memory))
    assert seen == ['independently overwritten body']


@pytest.mark.parametrize('projection', [[], None, 'unknown'])
def test_invalid_projection_rejected_without_installing_policy(projection):
    memory, _ = store()
    memory.add('body')
    DREAM(sigma=0, iterations=1).recover(inputs(memory))
    before = deepcopy(memory.recovery_policy)
    invalid = deepcopy(before)
    invalid['key_projection'] = projection
    with pytest.raises(ValueError, match='retrieval key'):
        restore_policy(memory, invalid)
    assert memory.recovery_policy == before


def test_completed_react_query_binding_survives_native_checkpoint_without_gold(tmp_path, monkeypatch, mem0_transport):
    source, memory, _, _ = make_agent(tmp_path / 'source', monkeypatch, ['42'], owned_store=True,
        external_memory_write='completed_turns')
    target, copied, _, _ = make_agent(tmp_path / 'target', monkeypatch, [], owned_store=True,
        external_memory_write='completed_turns')
    try:
        source.reset(AgentState())
        source.run(Task('task', 'original question', {'expected': 'PRIVATE_GOLD'}))
        row, = memory.snapshot()
        assert retrieval_keys(memory) == {memory_version(row.id, row.content): 'original question'}
        checkpoint = source.checkpoint(tmp_path / 'incident')
        target.restore_checkpoint(checkpoint)
        assert retrieval_keys(copied) == retrieval_keys(memory)
        copied.recovery_embed = lambda texts: [[1., 0.] if text == 'original question' else [0., 1.] for text in texts]
        DREAM(sigma=0, iterations=1, initial_utility=1).recover(inputs(copied))
        assert search(copied, 'original question')[0].metadata['dream_score'] == pytest.approx(1.)
        assert 'PRIVATE_GOLD' not in json.dumps(retrieval_keys(copied))
    finally:
        memory.close()
        copied.close()


def test_key_catalog_is_validated_before_checkpoint_materialization(tmp_path, monkeypatch, mem0_transport):
    source, memory, _, _ = make_agent(tmp_path / 'source', monkeypatch, [], owned_store=True)
    target, copied, _, _ = make_agent(tmp_path / 'target', monkeypatch, [], owned_store=True)
    try:
        row = memory.add('body')
        bind_retrieval_key(memory, row, 'original question')
        checkpoint = source.checkpoint(tmp_path / 'checkpoint')
        metadata, files = checkpoint.read()
        metadata['memory_retrieval_keys'] = {memory_version(row.id, row.content): []}
        invalid = Checkpoint.create(tmp_path / 'invalid', metadata, files)
        with pytest.raises(ValueError, match='retrieval key'):
            target.restore_checkpoint(invalid)
        assert not list((target.root / 'home').rglob('*'))
        assert copied.snapshot() == []
    finally:
        memory.close()
        copied.close()

