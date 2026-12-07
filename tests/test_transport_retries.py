"""Retry only completion transport before any agent tool or memory mutation."""

import io
import json
import ssl
import urllib.error

import pytest
from test_backbones import configured, reply  # noqa: F401

from memcure.core.llm import BackboneError, ChatMessage


@pytest.mark.parametrize("failure", [
    urllib.error.HTTPError("https://provider.example", 500, "server error", {}, io.BytesIO()),
    urllib.error.HTTPError("https://provider.example", 429, "limited", {}, io.BytesIO()),
    urllib.error.URLError(TimeoutError()),
    ConnectionResetError(),
])
def test_transient_completion_failure_is_retried_before_tool_execution(configured, monkeypatch, failure):
    client, _, trace = configured
    client.max_retries = 1
    monkeypatch.setattr("memcure.core.llm.time.sleep", lambda seconds: None)
    client._opener.open.side_effect = [failure, reply()]
    assert client.complete((ChatMessage("user", "private prompt"),)).content == "hello"
    assert client._opener.open.call_count == 2
    assert [e.payload["status"] for e in trace.events if e.event_type.value == "LLM_RESULT"] == ["failed", "completed"]
    assert len({e.artifact_id for e in trace.events if e.event_type.value == "LLM_CALL"}) == 2


def test_transient_retries_exhaust_at_the_declared_limit(configured, monkeypatch):
    client, _, trace = configured
    client.max_retries = 2
    monkeypatch.setattr("memcure.core.llm.time.sleep", lambda seconds: None)
    client._opener.open.side_effect = urllib.error.URLError(TimeoutError())
    with pytest.raises(BackboneError):
        client.complete((ChatMessage("user", "private prompt"),))
    assert client._opener.open.call_count == 3


def test_a_reply_from_another_model_is_refused_and_the_request_sent_again(configured, monkeypatch):
    client, _, trace = configured
    client.max_retries = 1
    waits = []
    monkeypatch.setattr("memcure.core.llm.time.sleep", waits.append)
    client._opener.open.side_effect = [reply("from the fallback", model="other-model"), reply()]
    result = client.complete((ChatMessage("user", "private prompt"),))
    assert (result.content, result.model, waits) == ("hello", "test-model", [60.0])
    first, second = (json.loads(call.args[0].data) for call in client._opener.open.call_args_list)
    assert "user" not in first and second == {**first, "user": "attempt-2"}
    assert [e.payload["status"] for e in trace.events if e.event_type.value == "LLM_RESULT"] == ["failed", "completed"]
    client._opener.open.side_effect = [reply(model="other-model"), reply(model="other-model")]
    with pytest.raises(BackboneError) as failure:
        client.complete((ChatMessage("user", "private prompt"),))
    assert failure.value.retryable


def test_a_gateway_timeout_is_retried_once(configured, monkeypatch):
    client, _, _ = configured
    client.max_retries = 8
    monkeypatch.setattr("memcure.core.llm.time.sleep", lambda seconds: None)
    client._opener.open.side_effect = urllib.error.HTTPError("https://provider.example", 504, "timeout", {}, io.BytesIO())
    with pytest.raises(BackboneError):
        client.complete((ChatMessage("user", "private prompt"),))
    assert client._opener.open.call_count == 2


@pytest.mark.parametrize("failure", [
    urllib.error.HTTPError("https://provider.example", 401, "unauthorized", {}, io.BytesIO()),
    urllib.error.URLError(ssl.SSLCertVerificationError("private certificate data")),
])
def test_permanent_failures_are_not_retried_or_exposed(configured, monkeypatch, failure):
    client, _, trace = configured
    client.max_retries = 2
    monkeypatch.setattr("memcure.core.llm.time.sleep", lambda seconds: pytest.fail("permanent failure cannot retry"))
    client._opener.open.side_effect = failure
    with pytest.raises(BackboneError):
        client.complete((ChatMessage("user", "private prompt"),))
    assert client._opener.open.call_count == 1
    assert "private certificate data" not in str([e.payload for e in trace.events])


def test_malformed_provider_response_is_not_retried(configured, monkeypatch):
    client, _, _ = configured
    client.max_retries = 2
    monkeypatch.setattr("memcure.core.llm.time.sleep", lambda seconds: pytest.fail("schema errors cannot retry"))
    client._opener.open.return_value = io.BytesIO(b"not-json")
    with pytest.raises(BackboneError):
        client.complete((ChatMessage("user", "private prompt"),))
    assert client._opener.open.call_count == 1


def test_default_without_retry_configuration_still_fails_fast(configured):
    client, _, trace = configured
    client._opener.open.side_effect = urllib.error.URLError(TimeoutError())
    with pytest.raises(BackboneError):
        client.complete((ChatMessage("user", "private prompt"),))
    assert client._opener.open.call_count == 1
    failure = trace.events[-1].payload
    assert failure["network_reason_type"] == "TimeoutError" and failure["retryable"] is True


def test_retry_count_is_loaded_and_bounded(configured):
    from dataclasses import replace
    from memcure.core.errors import ConfigurationError
    from memcure.core.llm import OpenAIChatBackbone

    _, config, _ = configured
    assert OpenAIChatBackbone(replace(config, params={**config.params, "max_retries": 2})).max_retries == 2
    for value in (-1, 9, True):
        with pytest.raises(ConfigurationError, match="max_retries"):
            OpenAIChatBackbone(replace(config, params={**config.params, "max_retries": value}))


def test_a_memory_embedding_gateway_timeout_is_retried_once(monkeypatch):
    from types import SimpleNamespace

    from memcure.core.errors import TransportExhausted
    from memcure.memory.flat import vectors

    class GatewayTimeout(Exception):
        status_code = 504

    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        raise GatewayTimeout()

    monkeypatch.setattr(vectors.time, "sleep", lambda seconds: None)
    client = SimpleNamespace(embeddings=SimpleNamespace(create=create))
    with pytest.raises(TransportExhausted):
        vectors.remote_embed(client, "embedder", ["text"], retries=8)
    assert len(calls) == 2


@pytest.mark.parametrize("status,sent", [(504, 2), (503, 3)])
def test_memory_embedding_clients_retry_by_the_shared_rule(monkeypatch, status, sent):
    from types import SimpleNamespace

    from memcure.core.llm import retried_embeddings

    class Transient(Exception):
        status_code = status

    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        raise Transient()

    monkeypatch.setattr("memcure.core.llm.time.sleep", lambda seconds: None)
    client = retried_embeddings(SimpleNamespace(embeddings=SimpleNamespace(create=create)), 2)
    with pytest.raises(Transient):
        client.embeddings.create(model="m", input=["x"])
    assert len(calls) == sent


def _gateway(answers):
    """A fake embeddings endpoint: ``answers`` maps a stripped text to the vectors it returns in turn."""
    from openai.types import CreateEmbeddingResponse, Embedding
    from openai.types.create_embedding_response import Usage
    calls = []

    def create(**kwargs):
        calls.append(kwargs["input"])
        rows = [Embedding(embedding=answers[text.strip()].pop(0), index=i, object="embedding")
                for i, text in enumerate(kwargs["input"])]
        return CreateEmbeddingResponse(data=rows, model="m", object="list",
                                       usage=Usage(prompt_tokens=1, total_tokens=1))
    return create, calls


def test_embeddings_are_sent_one_text_at_a_time_until_two_answers_agree():
    from types import SimpleNamespace

    from memcure.core.llm import retried_embeddings
    create, calls = _gateway({"a": [[0., 1.], [1., 0.], [1., 0.]], "b": [[0., 1.], [0., 1.]]})
    client = retried_embeddings(SimpleNamespace(embeddings=SimpleNamespace(create=create)), 0)
    response = client.embeddings.create(model="m", input=["a", "b"])
    assert [(row.index, row.embedding) for row in response.data] == [(0, [1., 0.]), (1, [0., 1.])]
    assert calls == [["a"], ["a "], ["a  "], ["b"], ["b "]]


def test_embeddings_without_two_agreeing_answers_fail():
    from types import SimpleNamespace

    from memcure.core.errors import IntegrationUnavailable
    from memcure.core.llm import retried_embeddings
    create, _ = _gateway({"a": [[1., 0.], [0., 1.], [-1., 0.], [0., -1.]]})
    client = retried_embeddings(SimpleNamespace(embeddings=SimpleNamespace(create=create)), 0)
    with pytest.raises(IntegrationUnavailable):
        client.embeddings.create(model="m", input="a")



def test_bge_m3_goes_to_cloudflare_only_and_never_falls_back_to_the_gateway(monkeypatch):
    from types import SimpleNamespace

    import memcure.core.llm as llm

    class TimedOut(Exception):
        status_code = 408

    class BadRequest(Exception):
        status_code = 400

    cloudflare_calls, failures = [], []

    def cloudflare(**kwargs):
        cloudflare_calls.append(kwargs["model"])
        if failures:
            raise failures.pop(0)
        return gateway(**kwargs)

    gateway, gateway_calls = _gateway({"a": [[1., 0.]] * 20})
    monkeypatch.setattr(llm, "_cloudflare_create", lambda timeout: cloudflare)
    monkeypatch.setattr(llm.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(llm, "embedding_sources", llm.Counter())
    client = llm.retried_embeddings(SimpleNamespace(embeddings=SimpleNamespace(create=gateway)), 0)

    client.embeddings.create(model="BAAI/bge-m3", input=["a"])  # two agreeing answers, both from Cloudflare
    assert cloudflare_calls == ["@cf/baai/bge-m3"] * 2 and llm.embedding_sources["cloudflare"] == 2
    failures.extend([TimedOut(), TimedOut()])  # resent on Cloudflare although the caller asked for no retry
    client.embeddings.create(model="BAAI/bge-m3", input=["a"])
    assert len(cloudflare_calls) == 6 and llm.embedding_sources["cloudflare_failed"] == 2
    failures.extend([TimedOut()] * (llm.CLOUDFLARE_RETRIES + 1))  # used up: the error, not the gateway
    with pytest.raises(TimedOut):
        client.embeddings.create(model="BAAI/bge-m3", input=["a"])
    failures.append(BadRequest())  # not transient: raised at once
    with pytest.raises(BadRequest):
        client.embeddings.create(model="BAAI/bge-m3", input=["a"])
    assert llm.embedding_sources["gateway"] == 0
    client.embeddings.create(model="other", input=["a"])  # a model Cloudflare does not mirror stays on the gateway
    assert llm.embedding_sources["gateway"] == 2 and cloudflare_calls.count("@cf/baai/bge-m3") == len(cloudflare_calls)


def test_embeddings_stay_on_the_gateway_without_cloudflare_variables(monkeypatch):
    import memcure.core.llm as llm
    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
    monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)
    assert llm._cloudflare_create(60) is None


def test_cloudflare_budget_counts_check_requests_and_is_shared_between_clients(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import openai
    from tokenizers import Tokenizer, models, pre_tokenizers

    from memcure.core.errors import IntegrationUnavailable
    from memcure.core.llm import retried_embeddings

    tokenizer = Tokenizer(models.WordLevel({"text": 0}, unk_token="text"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "test-account")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "test-token")
    monkeypatch.setenv("CLOUDFLARE_EMBEDDING_BUDGET_DB", str(tmp_path / "budget.db"))
    monkeypatch.setenv("CLOUDFLARE_EMBEDDING_TOKENIZER", str(tokenizer_path))
    monkeypatch.setenv("CLOUDFLARE_EMBEDDING_BUDGET_NEURONS", "1")
    text = " ".join(["text"] * 400)
    provider, calls = _gateway({text: [[1., 0.], [1., 0.]]})
    monkeypatch.setattr(openai, "OpenAI", lambda **kwargs: SimpleNamespace(embeddings=SimpleNamespace(create=provider)))

    def unused_gateway(**kwargs):
        pytest.fail("Cloudflare budget exhaustion must never fall back to the gateway")

    config = {"model": "BAAI/bge-m3", "input": [text]}
    first = retried_embeddings(SimpleNamespace(embeddings=SimpleNamespace(create=unused_gateway)), 0)
    second = retried_embeddings(SimpleNamespace(embeddings=SimpleNamespace(create=unused_gateway)), 0)
    assert first.embeddings.create(**config).data[0].embedding == [1., 0.]
    with pytest.raises(IntegrationUnavailable, match="daily embedding budget exhausted"):
        second.embeddings.create(**config)

    assert calls == [[text], [text + " "]]


def _refused(status=401):
    return urllib.error.HTTPError("https://provider.example", status, "refused", {}, io.BytesIO())


def test_a_refused_key_is_replaced_by_its_backup_once_per_request(configured, monkeypatch):
    client, _, _ = configured
    primary = client._api_key
    name = next(name for name, value in __import__("os").environ.items() if value == primary)
    monkeypatch.setenv(name + "_BACKUP", "backup-key")
    monkeypatch.setattr("memcure.core.llm.time.sleep", lambda seconds: None)
    sent = lambda: [call.args[0].get_header("Authorization") for call in client._opener.open.call_args_list]

    client._opener.open.side_effect = [_refused(), reply()]
    assert client.complete((ChatMessage("user", "prompt"),)).content == "hello"  # no retry budget needed
    assert sent() == [f"Bearer {primary}", "Bearer backup-key"]
    client._opener.open.side_effect = [reply()]
    client.complete((ChatMessage("user", "prompt"),))
    assert sent()[-1] == "Bearer backup-key"  # later requests keep the key that works

    client._opener.open.reset_mock()
    client._opener.open.side_effect = _refused(403)  # the backup refused too: no way back to the refused first key
    with pytest.raises(BackboneError):
        client.complete((ChatMessage("user", "prompt"),))
    assert client._opener.open.call_count == 1


def test_an_sdk_client_switches_to_its_backup_key_once_per_key(monkeypatch):
    from types import SimpleNamespace

    from memcure.core.llm import switch_key
    monkeypatch.setenv("SOME_KEY", "first")
    monkeypatch.setenv("SOME_KEY_BACKUP", "second")
    client = SimpleNamespace(api_key="first")
    assert not switch_key(client, "first", 500) and client.api_key == "first"
    assert switch_key(client, "first", 401) and client.api_key == "second"
    assert switch_key(client, "first", 401) and client.api_key == "second"  # a concurrent request: resend, no flip
    assert not switch_key(client, "second", 401) and client.api_key == "second"  # the first key was refused before
    assert not switch_key(SimpleNamespace(api_key="unpaired"), "unpaired", 401)


def test_the_two_keys_of_a_pair_take_turns_and_a_rate_limited_one_is_left_out(monkeypatch):
    from types import SimpleNamespace

    import memcure.core.llm as llm
    monkeypatch.setenv("SOME_KEY", "first")
    monkeypatch.setenv("SOME_KEY_BACKUP", "second")
    clock = {"now": 100.}
    monkeypatch.setattr(llm.time, "monotonic", lambda: clock["now"])
    client = SimpleNamespace(api_key="first")
    assert [llm.pick_key(client) for _ in range(4)] == ["first", "second", "first", "second"]
    assert llm.pick_key(SimpleNamespace(api_key="unpaired")) == "unpaired"

    assert llm.switch_key(client, "second", 429) and client.api_key == "first"  # resent at once with the other key
    assert [llm.pick_key(client) for _ in range(3)] == ["first"] * 3  # the limited key is left out
    assert not llm.switch_key(client, "first", 429)  # both limited: the caller waits its own retry delay
    clock["now"] += llm.RATE_LIMIT_PAUSE
    assert sorted(llm.pick_key(client) for _ in range(2)) == ["first", "second"]  # both back after the pause

    assert llm.switch_key(client, "first", 401)  # a refused key is left for good
    clock["now"] += 10 * llm.RATE_LIMIT_PAUSE
    assert [llm.pick_key(client) for _ in range(3)] == ["second"] * 3
