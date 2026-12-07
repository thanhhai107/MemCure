"""Guard A-MEM's owned synchronous SDK client; upstream source stays unchanged."""
import json
from time import monotonic, sleep
from uuid import uuid4

from memcure.core.errors import ConfigurationError, IntegrationUnavailable
from memcure.core.llm import (MAX_TRANSPORT_RETRIES, gives_up, pick_key, retry_delay, sdk_retry_after, switch_key,
                              transient_sdk_error, with_thinking, without_fallback)
from memcure.core.trace import EventType, TraceEvent

class _Transient(Exception):
    def __init__(self, status=None, retry_after=None):
        super().__init__()
        self.status, self.retry_after = status, retry_after



def generation_settings(params):
    settings = {key: params.get(key, default) for key, default in (
        ("llm_max_output_tokens", 1000), ("llm_temperature", 0.7),
        ("llm_enable_thinking", None), ("llm_timeout_seconds", 90), ("llm_max_retries", 0))}
    for key in ("llm_max_output_tokens", "llm_timeout_seconds"):
        value = settings[key]
        if type(value) is not int or value < 1:
            raise ConfigurationError(f"A-MEM {key} must be a positive integer")
    retries = settings["llm_max_retries"]
    if type(retries) is not int or not 0 <= retries <= MAX_TRANSPORT_RETRIES:
        raise ConfigurationError(f"A-MEM llm_max_retries must be an integer between 0 and {MAX_TRANSPORT_RETRIES}")
    temperature = settings["llm_temperature"]
    if type(temperature) not in (int, float) or not 0 <= temperature <= 2:
        raise ConfigurationError("A-MEM llm_temperature must be between 0 and 2")
    thinking = settings["llm_enable_thinking"]
    if thinking is not None and type(thinking) is not bool:
        raise ConfigurationError("A-MEM llm_enable_thinking must be boolean or null")
    return settings


def configure_transport(client, *, owner, settings, trace):
    client.chat.completions = _Completions(client.chat.completions, owner, settings, trace,
                                           getattr(client, "base_url", None), client)


class _Completions:
    def __init__(self, original, owner, settings, trace, base_url=None, client=None):
        self.original, self.owner, self.settings, self.trace = original, owner, settings, trace
        self.base_url, self.client = base_url, client

    def __getattr__(self, name):
        return getattr(self.original, name)

    def record(self, kind, identifier, payload):
        if self.trace is not None:
            self.trace.record(TraceEvent(self.trace.run_id, kind, identifier,
                backend="amem", payload={"source": "amem_model", **payload}))

    def create(self, **kwargs):
        kwargs.update(max_tokens=self.settings["llm_max_output_tokens"],
                      temperature=self.settings["llm_temperature"])
        thinking = self.settings["llm_enable_thinking"]
        if thinking is not None:
            kwargs["extra_body"] = with_thinking(kwargs.get("extra_body"), thinking, self.base_url)
        if body := without_fallback(kwargs.get("extra_body") or {}, self.base_url):
            kwargs["extra_body"] = body
        retries = self.settings["llm_max_retries"]
        for attempt in range(retries + 1):
            try:
                return self._attempt(kwargs, thinking, attempt + 1, retries=retries)
            except _Transient as retry:
                sleep(retry_delay(attempt, status=retry.status, retry_after=retry.retry_after))
        raise AssertionError("A-MEM completion retry loop exhausted")

    def _attempt(self, kwargs, thinking, attempt, *, retries):
        identifier, started = f"amem-model:{uuid4().hex}", monotonic()
        self.record(EventType.LLM_CALL, identifier, {"model": kwargs.get("model"),
            "max_output_tokens": kwargs["max_tokens"], "temperature": kwargs["temperature"],
            "enable_thinking": thinking, "attempt": attempt})
        metadata = {}
        used = pick_key(self.client) if self.client is not None else None  # the two gateway keys take turns
        try:
            response = self.original.create(**kwargs)
            choice = response.choices[0] if response.choices else None
            message = getattr(choice, "message", None)
            content, finish = getattr(message, "content", None), getattr(choice, "finish_reason", None)
            usage = response.usage
            metadata = {"finish_reason": finish, "content_chars": len(content or ""),
                "reasoning_chars": len(getattr(message, "reasoning_content", None) or ""),
                "input_tokens": getattr(usage, "prompt_tokens", None),
                "output_tokens": getattr(usage, "completion_tokens", None)}
            reason = ("refusal" if getattr(message, "refusal", None) else
                      "empty" if finish == "stop" and not (content or "").strip() else
                      finish if finish != "stop" else None)
            if reason is not None or not content:
                metadata["failure_reason"] = reason or "empty"
                raise IntegrationUnavailable(f"A-MEM model completion rejected: {metadata['failure_reason']}")
            try:
                data = json.loads(content)
                metadata["valid_json"] = True
            except json.JSONDecodeError as error:
                metadata.update(valid_json=False, failure_reason="invalid_json",
                                json_error_line=error.lineno, json_error_column=error.colno)
                raise IntegrationUnavailable("A-MEM model returned invalid JSON") from error
            schema = (kwargs.get("response_format") or {}).get("json_schema", {}).get("schema")
            if schema is not None:
                from jsonschema import ValidationError, validate
                try:
                    validate(data, schema)
                    metadata["valid_schema"] = True
                except ValidationError as error:
                    metadata.update(valid_schema=False, failure_reason="invalid_schema")
                    raise IntegrationUnavailable("A-MEM model returned invalid schema") from error
            if isinstance(data, dict) and type(data.get("should_evolve")) is bool:
                metadata["should_evolve"] = data["should_evolve"]
            self.record(EventType.LLM_RESULT, identifier, {**metadata, "status": "completed",
                "wall_clock_seconds": monotonic() - started})
            return response
        except Exception as error:
            status = getattr(error, "status_code", None)
            # A refused or rate-limited key: the attempt is sent again at once with the other key of the pair.
            switched = attempt <= retries and self.client is not None and switch_key(self.client, used, status)
            retry = switched or (not gives_up(attempt - 1, retries, status)
                                 and not isinstance(error, IntegrationUnavailable) and transient_sdk_error(error))
            self.record(EventType.LLM_RESULT, identifier, {**metadata,
                "status": "retried" if retry else "failed",
                "error_type": type(error).__name__, "http_status": getattr(error, "status_code", None),
                "wall_clock_seconds": monotonic() - started})
            if retry:
                raise _Transient(None if switched else status, 0 if switched else sdk_retry_after(error)) from error
            self.owner.model_failure = error
            if isinstance(error, IntegrationUnavailable):
                raise
            raise IntegrationUnavailable(f"A-MEM model request failed ({type(error).__name__})") from error
