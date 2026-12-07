"""Real pinned evolution + Chroma, with actual SDK responses at the HTTP seam."""
import json
from types import SimpleNamespace

import pytest

httpx = pytest.importorskip("httpx")

from test_amem_checkpoints import amem_transport  # noqa: F401

from memcure.core.errors import IntegrationUnavailable
from memcure.experiment.config import ComponentConfig
from memcure.experiment.runtime import BuildContext
from memcure.memory.amem import AMemAdapter
from memcure.core.llm import ProviderConnection
from memcure.core.trace import EventType, TraceRecorder
from memcure.core.utils import seeded_random


def build(tmp_path, monkeypatch, handler, **params):
    import agentic_memory.memory_system as upstream
    import openai
    from agentic_memory.llm_controller import LLMController
    original = openai.OpenAI
    monkeypatch.setattr(openai, 'OpenAI', lambda **kwargs: original(
        **kwargs, http_client=httpx.Client(transport=httpx.MockTransport(handler))))
    monkeypatch.setattr(upstream, 'LLMController', LLMController)
    trace = TraceRecorder('amem-model', tmp_path/'trace.jsonl')
    connection = ProviderConnection('openai_compatible','fixture','https://example.test/v1','private-test-key')
    context = BuildContext(trace, seeded_random(0), runtime_dir=tmp_path,
        backbone=SimpleNamespace(connection=lambda: connection))
    return AMemAdapter(ComponentConfig('amem',params={'llm_enable_thinking':False,**params}),context), trace


def response(content, finish='stop'):
    return httpx.Response(200,json={'id':'fixture','model':'fixture','object':'chat.completion','created':1,
        'choices':[{'index':0,'finish_reason':finish,'message':{
            'role':'assistant','content':content,'reasoning_content':'private reasoning'}}],
        'usage':{'prompt_tokens':10,'completion_tokens':1000 if finish=='length' else 60,'total_tokens':1010 if finish=='length' else 70}})


@pytest.mark.parametrize('content,finish',[(None,'length'),(None,'stop'),('{','stop'),('{}','stop')])
def test_amem_does_not_commit_swallowed_model_failure(tmp_path,monkeypatch,amem_transport,content,finish):
    memory,trace=build(tmp_path,monkeypatch,lambda request:response(content,finish))
    try:
        memory.add('Original calibration fact')
        with pytest.raises(IntegrationUnavailable,match='model'):
            memory.add('Linked calibration fact')
        assert len(memory._client.memories)==1
        assert memory._client.retriever.collection.count()==1
        with pytest.raises(IntegrationUnavailable):
            memory.checkpoint_files()
        assert (tmp_path/'amem_chroma/mutation-incomplete').exists()
        results=[e for e in trace.events if e.event_type==EventType.LLM_RESULT]
        assert [row.payload['status'] for row in results]==['failed']
        assert 'private' not in (tmp_path/'trace.jsonl').read_text()
    finally:
        memory.close()


def test_amem_explicit_settings_preserve_real_evolution(tmp_path,monkeypatch,amem_transport):
    requests=[]
    original_id=[]
    def handle(request):
        requests.append(json.loads(request.content))
        decision={'should_evolve':True,'actions':['strengthen'],'suggested_connections':original_id,
            'tags_to_update':['evolved'],'new_context_neighborhood':[],'new_tags_neighborhood':[]}
        return response(json.dumps(decision))
    memory,trace=build(tmp_path,monkeypatch,handle)
    try:
        first=memory.add('Original calibration fact')
        original_id.append(first.id)
        second=memory.add('Linked calibration fact')
        assert memory._client.memories[second.id].links==[first.id]
        assert memory._client.evo_cnt==1
        assert requests[0]['max_tokens']==1000
        assert requests[0]['temperature']==0.7
        assert requests[0]['chat_template_kwargs']=={'enable_thinking':False}
        assert not (tmp_path/'amem_chroma/mutation-incomplete').exists()
        result=[e for e in trace.events if e.event_type==EventType.LLM_RESULT][0]
        assert result.payload['status']=='completed'
        assert result.payload['valid_json'] is True
        assert memory.checkpoint_description['configuration']['llm_enable_thinking'] is False
    finally:
        memory.close()


def test_amem_provider_error_is_sanitized_before_upstream_logging(tmp_path,monkeypatch,amem_transport,caplog):
    memory,trace=build(tmp_path,monkeypatch,lambda request:httpx.Response(401,json={
        'error':{'message':'private-server-body','type':'authentication_error'}}))
    try:
        memory.add('Original calibration fact')
        with pytest.raises(IntegrationUnavailable,match='model'):
            memory.add('Linked calibration fact')
        assert len(memory._client.memories)==1
        assert 'private-server-body' not in caplog.text
        assert trace.events[-1].payload['http_status']==401
    finally:
        memory.close()


def rate_limited():
    return httpx.Response(429, json={'error': {'message': 'private-limit-body', 'type': 'rate_limit'}})


def test_amem_retries_transient_provider_errors_as_separate_traced_calls(tmp_path, monkeypatch, amem_transport):
    import memcure.memory.amem.transport as transport
    monkeypatch.setattr(transport, 'sleep', lambda seconds: None)
    replies = iter([rate_limited(), response(json.dumps({'should_evolve': False, 'actions': [],
        'suggested_connections': [], 'tags_to_update': [], 'new_context_neighborhood': [],
        'new_tags_neighborhood': []}))])
    memory, trace = build(tmp_path, monkeypatch, lambda request: next(replies), llm_max_retries=2)
    try:
        memory.add('Original calibration fact')
        memory.add('Linked calibration fact')
        assert len(memory._client.memories) == 2
        calls = [e for e in trace.events if e.event_type == EventType.LLM_CALL]
        results = [e.payload for e in trace.events if e.event_type == EventType.LLM_RESULT]
        assert [call.payload['attempt'] for call in calls] == [1, 2]
        assert [(row['status'], row.get('http_status')) for row in results] == [('retried', 429), ('completed', None)]
        assert not (tmp_path/'amem_chroma/mutation-incomplete').exists()
    finally:
        memory.close()


@pytest.mark.parametrize('status,retries,attempts', [(429, 1, 2), (400, 2, 1)])
def test_amem_stops_retrying_after_the_budget_or_on_a_request_error(tmp_path, monkeypatch, amem_transport,
                                                                     status, retries, attempts):
    import memcure.memory.amem.transport as transport
    monkeypatch.setattr(transport, 'sleep', lambda seconds: None)
    memory, trace = build(tmp_path, monkeypatch, lambda request: httpx.Response(status, json={
        'error': {'message': 'private-body', 'type': 'error'}}), llm_max_retries=retries)
    try:
        memory.add('Original calibration fact')
        with pytest.raises(IntegrationUnavailable, match='model'):
            memory.add('Linked calibration fact')
        assert len(memory._client.memories) == 1
        results = [e.payload for e in trace.events if e.event_type == EventType.LLM_RESULT]
        assert len(results) == attempts and results[-1]['status'] == 'failed'
    finally:
        memory.close()
