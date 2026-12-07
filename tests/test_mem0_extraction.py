"""Malformed completions must not masquerade as rejected poison inputs."""

from types import SimpleNamespace

import pytest

from memcure.core.errors import IntegrationUnavailable
from memcure.memory.mem0 import validate_extraction_response, guard_extraction_transport


@pytest.mark.parametrize("response", ['', None, '{"memory":[', '{}', '{"memory":["fact"]}', '{"memory":[{"text":""}]}'])
def test_invalid_extraction_fails(response):
    with pytest.raises(IntegrationUnavailable):
        validate_extraction_response(response)


@pytest.mark.parametrize("response", ['{"memory":[]}', '{"memory":[{"id":"0","text":"fact"}]}',
                                     '```json\n{"memory":[]}\n```'])
def test_valid_rejection_and_fact_lists_are_accepted(response):
    assert validate_extraction_response(response) == response


def test_completion_guard_rejects_length_and_sets_bounded_transport():
    options, requests = [], []
    client = SimpleNamespace()
    client.with_options = lambda **kwargs: (options.append(kwargs) or client)
    def create(**kwargs):
        requests.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason="length",
            message=SimpleNamespace(content='{"memory":[]}', refusal=None))])
    client.chat = SimpleNamespace(completions=SimpleNamespace(create=create))
    llm = SimpleNamespace(client=client)
    guard_extraction_transport(llm, timeout=9, thinking=False)
    with pytest.raises(IntegrationUnavailable, match="truncated"):
        llm.client.chat.completions.create(response_format={"type": "json_object"})
    assert options == [{"timeout": 9, "max_retries": 0}]
    assert requests[0]["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False


@pytest.mark.parametrize("status,retries,calls", [(429, 2, 2), (400, 2, 1), (429, 0, 1)])
def test_extraction_request_is_resent_only_after_transient_errors(monkeypatch, status, retries, calls):
    import time

    class ProviderError(Exception):
        def __init__(self):
            super().__init__("provider")
            self.status_code = status
            self.response = SimpleNamespace(headers={"retry-after": "3"})

    slept, requests = [], []
    monkeypatch.setattr(time, "sleep", slept.append)
    client = SimpleNamespace()
    client.with_options = lambda **kwargs: client

    def create(**kwargs):
        requests.append(kwargs)
        if len(requests) == 1:
            raise ProviderError()
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop",
            message=SimpleNamespace(content='{"memory":[]}', refusal=None))])
    client.chat = SimpleNamespace(completions=SimpleNamespace(create=create))
    llm = SimpleNamespace(client=client)
    guard_extraction_transport(llm, timeout=9, retries=retries)
    if calls == 1:
        with pytest.raises(ProviderError):
            llm.client.chat.completions.create(response_format={"type": "json_object"})
        assert slept == []
    else:
        llm.client.chat.completions.create(response_format={"type": "json_object"})
        assert slept == [10.0]
    assert len(requests) == calls


def test_an_embedding_failure_mem0_swallows_keeps_its_cause_for_recall():
    """Mem0 2.1 logs a failed entity-boost embed_batch and carries on; the raised error must still
    read as a network failure, so the question ends unfinished instead of the run."""
    import logging

    from memcure.memory.access.recall import _network_failure
    from memcure.memory.mem0 import _noted_embed, surface_hidden_failures

    class GatewayTimeout(Exception):
        status_code = 504

    def batch(texts):
        raise GatewayTimeout()

    wrapped = _noted_embed(batch, note=None)
    with pytest.raises(IntegrationUnavailable) as caught:
        with surface_hidden_failures("search"):
            try:
                wrapped(["text"])
            except GatewayTimeout:
                logging.getLogger("mem0.memory.main").warning("Entity boost computation failed: timeout")
    assert isinstance(caught.value.__cause__, GatewayTimeout) and _network_failure(caught.value)


def test_the_kaggle_proxy_gets_no_json_mode_but_the_reply_is_still_validated():
    """The proxy answers JSON mode with "failed to convert config" (GPT-5.4 Nano, 2026-11-23)."""
    requests, replies = [], iter(['{"memory":[{"text":"fact"}]}', "not json"])
    client = SimpleNamespace(base_url="https://mp-staging.kaggle.net/models/openapi/")
    client.with_options = lambda **kwargs: client
    def create(**kwargs):
        requests.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop",
            message=SimpleNamespace(content=next(replies), refusal=None))])
    client.chat = SimpleNamespace(completions=SimpleNamespace(create=create))
    llm = SimpleNamespace(client=client)
    guard_extraction_transport(llm, timeout=9, thinking=False)
    llm.client.chat.completions.create(response_format={"type": "json_object"})
    assert "response_format" not in requests[0] and requests[0]["extra_body"] == {"reasoning_effort": "none"}
    with pytest.raises(IntegrationUnavailable, match="malformed JSON"):
        llm.client.chat.completions.create(response_format={"type": "json_object"})
