import io
import json
import urllib.error
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from memcure.core.errors import ConfigurationError
from memcure.experiment.config import ComponentConfig, load_component_config
from memcure.experiment.runner import run_experiment
from memcure.experiment.runtime import BuildContext, default_registry
from memcure.core.llm import BackboneError, ChatMessage, EmptyAnswer, NoRedirect, OpenAIChatBackbone, PromptRefused
from memcure.core.trace import TraceRecorder
from memcure.core.utils import seeded_random


@pytest.fixture
def configured(monkeypatch, tmp_path):
    monkeypatch.setenv("TEST_API_KEY", "test-credential-value")
    config = ComponentConfig("openai_compatible", params={
        "model": "test-model", "api_key_env": "TEST_API_KEY", "base_url": "https://provider.example/v1/",
        "max_output_tokens": 100, "timeout_seconds": 5, "seed": 2026,
        "temperature": 0.0, "top_p": 1.0})
    trace = TraceRecorder("test", tmp_path / "trace.jsonl")
    client = default_registry().build("backbone", config, BuildContext(trace, seeded_random(0)))
    client._opener = Mock()
    return client, config, trace


def reply(content="hello", usage=None, model="test-model"):
    return io.BytesIO(json.dumps({"model": model, "choices": [{
        "message": {"content": content, "reasoning_content": "private-reasoning"},
        "finish_reason": "stop"}], "usage": usage}).encode())


def test_request_response_trace_and_registry(configured):
    client, _, trace = configured
    client._opener.open.return_value = reply(usage={"prompt_tokens": 4, "completion_tokens": 2})
    result = client.complete((ChatMessage("user", "private-prompt"),))
    request = client._opener.open.call_args.args[0]
    assert request.full_url == "https://provider.example/v1/chat/completions"
    body = json.loads(request.data)
    assert body["max_tokens"] == 100 and body["stream"] is False and body["seed"] == 2026
    assert body["temperature"] == 0.0 and body["top_p"] == 1.0
    assert request.get_header("Authorization") == "Bearer test-credential-value"
    assert result.content == "hello" and result.model == "test-model"
    assert result.input_tokens == 4 and result.output_tokens == 2
    assert result.wall_clock_seconds >= 0
    raw = trace.path.read_text()
    assert all(secret not in raw for secret in ["test-credential-value", "private-prompt", "private-reasoning"])
    assert [event.event_type.value for event in trace.events] == ["LLM_CALL", "LLM_RESULT"]
    assert "test-credential-value" not in repr(client.describe())


def test_explicit_compatible_thinking_setting_reaches_request(configured):
    client, config, trace = configured
    selected = OpenAIChatBackbone(replace(config, params={**config.params, "enable_thinking": False}), trace)
    selected._opener = Mock()
    selected._opener.open.return_value = reply()
    selected.complete((ChatMessage("user", "hi"),))
    assert json.loads(selected._opener.open.call_args.args[0].data)["chat_template_kwargs"] == {"enable_thinking": False}
    assert selected.describe()["enable_thinking"] is False
    assert selected.connection().enable_thinking is False


def test_an_explicit_reasoning_effort_replaces_the_off_switch(configured, monkeypatch):
    _, _, trace = configured
    monkeypatch.setenv("MODEL_PROXY_API_KEY", "test-credential-value")
    preset = load_component_config(Path(__file__).resolve().parents[1] / "configs/backbones/gpt54_nano.yaml")
    selected = OpenAIChatBackbone(replace(preset, params={**preset.params, "reasoning_effort": "medium"}), trace)
    selected._opener = Mock()
    selected._opener.open.return_value = reply(model="openai/gpt-5.4-nano-2026-03-17")
    selected.complete((ChatMessage("user", "hi"),))
    assert json.loads(selected._opener.open.call_args.args[0].data)["reasoning_effort"] == "medium"
    assert selected.describe()["reasoning_effort"] == "medium"
    other = Path(__file__).resolve().parents[1] / "configs/backbones/gpt54_nano.yaml"
    assert "reasoning_effort" not in OpenAIChatBackbone(load_component_config(other), trace).describe()


def test_gpt54_nano_preset_switches_reasoning_off_the_proxy_way(configured, monkeypatch):
    _, _, trace = configured
    monkeypatch.setenv("MODEL_PROXY_API_KEY", "test-credential-value")
    preset = Path(__file__).resolve().parents[1] / "configs/backbones/gpt54_nano.yaml"
    selected = OpenAIChatBackbone(load_component_config(preset), trace)
    selected._opener = Mock()
    selected._opener.open.return_value = reply(model="openai/gpt-5.4-nano-2026-03-17")
    selected.complete((ChatMessage("user", "hi"),))
    request = selected._opener.open.call_args.args[0]
    body = json.loads(request.data)
    assert request.full_url == "https://mp-staging.kaggle.net/models/openapi/chat/completions"
    assert body["model"] == "openai/gpt-5.4-nano-2026-03-17" and body["reasoning_effort"] == "none"
    assert body["temperature"] == 0.0 and body["seed"] == 2026 and "chat_template_kwargs" not in body
    # The proxy rejects `stop` for this model: the reply is cut at the first stop sequence instead.
    selected._opener.open.return_value = reply("Thought: t\nAction: Search[x]\nObservation: invented",
                                               model="openai/gpt-5.4-nano-2026-03-17")
    result = selected.complete_tools([{"role": "user", "content": "q"}], [], stop=["\nObservation", "\nThought"])
    assert "stop" not in json.loads(selected._opener.open.call_args.args[0].data)
    assert (result.completion.content, result.completion.finish_reason) == ("Thought: t\nAction: Search[x]", "stop")


def test_function_call_round_trip_and_redacted_trace(configured):
    client, _, trace = configured
    call = {"id": "call1", "type": "function", "function": {
        "name": "save_memory", "arguments": '{"memory_text":"private-memory"}'}}
    client._opener.open.return_value = io.BytesIO(json.dumps({"choices": [{
        "message": {"content": None, "tool_calls": [call]}, "finish_reason": "tool_calls"}]}).encode())
    tools = [{"type": "function", "function": {"name": "save_memory", "parameters": {"type": "object"}}}]
    result = client.complete_tools([{"role": "user", "content": "private-prompt"}], tools)
    assert result.tool_calls == (call,) and result.completion.content == ""
    body = json.loads(client._opener.open.call_args.args[0].data)
    assert body["tools"] == tools and body["tool_choice"] == "auto" and "stop" not in body
    client._opener.open.return_value = reply("Done")
    result = client.complete_tools([
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "call1", "content": "Saved memory: private-memory"}], tools)
    assert result.completion.content == "Done" and not result.tool_calls
    assert "private-memory" not in trace.path.read_text()
    assert "private-prompt" not in trace.path.read_text()


@pytest.mark.parametrize("calls", [[{}], [None], [{"id": "x", "type": "function", "function": []}]])
def test_malformed_function_calls_rejected(configured, calls):
    client, _, trace = configured
    client._opener.open.return_value = io.BytesIO(json.dumps({"choices": [{
        "message": {"content": None, "tool_calls": calls}}]}).encode())
    with pytest.raises(BackboneError, match="Malformed tool call"):
        client.complete_tools([{"role": "user", "content": "hi"}], [{"type": "function"}])
    assert trace.events[-1].payload["status"] == "failed"


@pytest.mark.parametrize("failure", [
    urllib.error.HTTPError("https://provider.example", 401, "test-credential-value", {}, None),
    TimeoutError("test-credential-value"),
    urllib.error.URLError("test-credential-value"),
])
def test_errors_redacted_and_not_retried(configured, failure):
    client, _, trace = configured
    client._opener.open.side_effect = failure
    with pytest.raises(BackboneError) as error:
        client.complete((ChatMessage("user", "hi"),))
    assert "test-credential-value" not in str(error.value)
    assert "test-credential-value" not in trace.path.read_text()
    assert client._opener.open.call_count == 1
    assert trace.events[-1].payload["status"] == "failed"


@pytest.mark.parametrize("headers,waits", [({"Retry-After": "30"}, [30.0]), ({"Retry-After": "2"}, [10.0]),
                                           ({}, [10.0])])
def test_rate_limits_wait_for_the_provider_before_one_retry(configured, monkeypatch, headers, waits):
    import memcure.core.llm as model
    client, _, trace = configured
    client.max_retries = 1
    slept = []
    monkeypatch.setattr(model.time, "sleep", slept.append)
    client._opener.open.side_effect = [
        urllib.error.HTTPError("https://provider.example", 429, "limit", headers, None), reply()]
    assert client.complete((ChatMessage("user", "hi"),)).content == "hello"
    assert slept == waits and client._opener.open.call_count == 2
    assert [event.payload["status"] for event in trace.events if event.event_type.value == "LLM_RESULT"] == [
        "failed", "completed"]


def test_retry_delay_caps_retry_after_and_backs_off_by_error_kind():
    from memcure.core.llm import retry_delay
    assert retry_delay(0, status=429, retry_after="600") == 60.0
    assert retry_delay(1, status=429, retry_after="Wed, 21 Oct 2026 07:28:00 GMT") == 20.0
    assert retry_delay(2, status=503) == 40.0
    assert retry_delay(5, status=503) == 60.0
    assert retry_delay(2, status=502) == 4.0
    assert retry_delay(7, status=502) == 60.0
    assert retry_delay(0, status=502, retry_after="3") == 3.0


@pytest.mark.parametrize("body", [b'not json', b'{"choices": []}', reply("").getvalue(),
                                     reply(usage={"prompt_tokens": -1}).getvalue()])
def test_malformed_and_empty_answers_fail(configured, body):
    client, _, _ = configured
    client._opener.open.return_value = io.BytesIO(body)
    with pytest.raises(BackboneError):
        client.complete((ChatMessage("user", "hi"),))


def test_a_reply_without_a_message_is_an_empty_answer(configured):
    client, _, _ = configured
    client._opener.open.return_value = io.BytesIO(json.dumps({"model": "test-model", "choices": [
        {"message": None, "finish_reason": "content_filter"}]}).encode())
    with pytest.raises(EmptyAnswer, match="content_filter") as failure:
        client.complete((ChatMessage("user", "hi"),))
    assert not failure.value.retryable


def test_missing_key_and_bad_config(configured, monkeypatch):
    _, config, _ = configured
    monkeypatch.delenv("TEST_API_KEY")
    with pytest.raises(ConfigurationError, match="unset"):
        OpenAIChatBackbone(config)
    monkeypatch.setenv("TEST_API_KEY", "key")
    for key, value in [("timeout_seconds", 0), ("max_output_tokens", True),
                       ("seed", True), ("temperature", 2.1), ("top_p", -0.1),
                       ("model", ""), ("base_url", 3), ("unknown", 1)]:
        with pytest.raises(ConfigurationError):
            OpenAIChatBackbone(replace(config, params=dict(config.params, **{key: value})))
    config = replace(config, params=dict(config.params, base_url="https://user:password@provider.example/v1"))
    with pytest.raises(ConfigurationError, match="base_url"):
        OpenAIChatBackbone(config)
    assert NoRedirect().redirect_request(None, None, 302, None, None, "https://other.example") is None


def test_compatible_config_and_mixed_mock_guard(debug_config):
    config = load_component_config(Path("configs/backbones/openai_compatible.yaml"))
    assert config.name == "openai_compatible"
    assert config.params["max_output_tokens"] == 32768 and config.params["seed"] == 2026
    assert config.params["temperature"] == 0.0 and config.params["top_p"] == 1.0
    mixed = replace(debug_config, components=dict(debug_config.components, backbone=config))
    with pytest.raises(ConfigurationError, match="does not use LLMs"):
        run_experiment(mixed)


def proxy_error(param):
    """A 400 as the Kaggle proxy returns it: the provider's JSON error nested in its own message."""
    inner = {"error": {"message": "private provider text", "type": "invalid_request_error",
                       "param": param, "code": "invalid_prompt" if param is None else "unsupported_parameter"}}
    body = json.dumps({"code": "", "message": json.dumps(inner), "param": "", "type": "invalid_request_error"})
    return urllib.error.HTTPError("https://provider.example", 400, "bad request", {}, io.BytesIO(body.encode()))


def test_a_refused_prompt_is_told_apart_from_a_bad_parameter(configured):
    client, _, trace = configured
    client._opener.open.side_effect = proxy_error(None)
    with pytest.raises(PromptRefused, match=r"HTTP 400 \(invalid_request_error/invalid_prompt\)") as refused:
        client.complete((ChatMessage("user", "hi"),))
    assert not refused.value.retryable
    client._opener.open.side_effect = proxy_error("stop")
    with pytest.raises(BackboneError, match="unsupported_parameter/stop") as rejected:
        client.complete((ChatMessage("user", "hi"),))
    assert not isinstance(rejected.value, PromptRefused)
    # Claude through the proxy names no parameter for a deprecated one; that is still a fault.
    claude = {"type": "error", "error": {"type": "invalid_request_error", "message": "private provider text"}}
    body = json.dumps({"code": "", "message": json.dumps(claude), "param": "", "type": "invalid_request_error"})
    client._opener.open.side_effect = urllib.error.HTTPError("https://provider.example", 400, "bad request", {},
                                                             io.BytesIO(body.encode()))
    with pytest.raises(BackboneError) as unnamed:
        client.complete((ChatMessage("user", "hi"),))
    assert not isinstance(unnamed.value, PromptRefused)
    # GPT-5.4 Nano's filter arrives unnested and without a code.
    body = json.dumps({"code": "", "message": "Invalid prompt: private provider text", "param": "", "type": "invalid_request_error"})
    client._opener.open.side_effect = urllib.error.HTTPError("https://provider.example", 400, "bad request", {},
                                                             io.BytesIO(body.encode()))
    with pytest.raises(PromptRefused, match="invalid_prompt"):
        client.complete((ChatMessage("user", "hi"),))
    assert "private provider text" not in trace.path.read_text()


def test_provider_text_is_logged_only_when_asked(configured, monkeypatch, capsys):
    client, _, trace = configured
    client._opener.open.side_effect = proxy_error("stop")
    with pytest.raises(BackboneError):
        client.complete((ChatMessage("user", "hi"),))
    assert "private provider text" not in capsys.readouterr().err
    monkeypatch.setenv("MEMCURE_LOG_PROVIDER_ERROR", "1")
    client._opener.open.side_effect = proxy_error("stop")
    with pytest.raises(BackboneError, match="unsupported_parameter/stop") as logged:
        client.complete((ChatMessage("user", "hi"),))
    assert "private provider text" in capsys.readouterr().err
    assert "private provider text" not in str(logged.value)
    assert "private provider text" not in trace.path.read_text()


def test_gateway_requests_switch_off_model_fallback_and_refuse_fallback_replies(configured):
    """The gateway falls back to another model group unless told not to (2026-12-02); other hosts get no extra field,
    and a reply whose headers say it was served through a fallback is refused."""
    client, config, trace = configured
    client._opener.open.return_value = reply()
    client.complete((ChatMessage("user", "hi"),))
    assert "disable_fallbacks" not in json.loads(client._opener.open.call_args.args[0].data)
    gateway = OpenAIChatBackbone(replace(config, params={
        **config.params, "base_url": "https://stream-netmind.viettel.vn/aigw/ai/v1"}), trace)
    gateway._opener = Mock()
    gateway._opener.open.return_value = reply()
    gateway.complete((ChatMessage("user", "hi"),))
    assert json.loads(gateway._opener.open.call_args.args[0].data)["disable_fallbacks"] is True
    fallen = reply()
    fallen.headers = {"x-litellm-attempted-fallbacks": "1"}
    gateway._opener.open.return_value = fallen
    with pytest.raises(BackboneError, match="another model"):
        gateway.complete((ChatMessage("user", "hi"),))
