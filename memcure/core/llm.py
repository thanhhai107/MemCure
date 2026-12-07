"""Model messages, connection validation and OpenAI-compatible completions."""

from __future__ import annotations

import atexit
import json
import math
import os
import socket
import ssl
import sys
import threading
import time
from collections import Counter
from http.client import IncompleteRead, RemoteDisconnected
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Protocol
from urllib.parse import urlsplit
from uuid import uuid4

from memcure.core.errors import ConfigurationError, IntegrationUnavailable
from memcure.experiment.config import ComponentConfig
from memcure.core.trace import EventType, TraceEvent, TraceRecorder


def with_thinking(body, enable_thinking, base_url):
    """`body` with the thinking switch its provider reads: the Kaggle Model Proxy takes OpenAI's
    reasoning_effort (its OpenAI models accept tools, temperature 0 and a seed only with "none"; switched
    on, the provider's default effort applies); vLLM servers such as the gateway take chat_template_kwargs."""
    body = dict(body or {})
    if enable_thinking is None:
        return body
    if urlsplit(str(base_url)).hostname == KAGGLE_PROXY_HOST:
        if not enable_thinking:
            body["reasoning_effort"] = "none"
    else:
        body["chat_template_kwargs"] = {**body.get("chat_template_kwargs", {}), "enable_thinking": enable_thinking}
    return body


@dataclass(frozen=True)
class ChatMessage:
    """One plain-text system, user or assistant message."""

    role: str
    content: str

    def __post_init__(self) -> None:
        if self.role not in {"system", "user", "assistant"} or not isinstance(self.content, str):
            raise ValueError("Expected a text system/user/assistant message")


@dataclass(frozen=True)
class ChatResult:
    """Provider answer and measured usage; missing counts remain unknown."""

    content: str
    model: str
    finish_reason: str | None
    input_tokens: int | None
    output_tokens: int | None
    wall_clock_seconds: float
    artifact_id: str | None = None


@dataclass(frozen=True)
class CallObservation:
    """Observed request inputs supplied by a caller that owns the tool loop."""

    task_id: str
    parent_artifact_ids: tuple[str, ...] = ()
    memory_ids: tuple[str, ...] = ()
    framework: str | None = None
    backend: str | None = None
    payload: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ToolChatResult:
    """Text completion metadata plus validated Chat Completions tool calls."""

    completion: ChatResult
    tool_calls: tuple[dict, ...]


@dataclass(frozen=True)
class ProviderConnection:
    """Resolved runtime connection. Never serialize: contains transport credentials."""

    provider: str
    model: str
    base_url: str
    api_key: str = field(repr=False)
    timeout_seconds: float = 60
    max_output_tokens: int = 512
    seed: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    enable_thinking: bool | None = None


class LLMBackbone(Protocol):
    """Agent adapters consume this interface instead of provider response objects."""

    def complete(self, messages: tuple[ChatMessage, ...]) -> ChatResult:
        """Generate one non-streaming answer, or raise a sanitized provider error."""
        ...

    def describe(self) -> dict:
        """Return resolved model/endpoint/settings metadata without credentials."""
        ...


TRANSIENT_STATUS = {408, 429, 500, 502, 503, 504}
PROMPT_SCORING_WAIT = 60.0  # seconds before each retry of a prompt log-probability request
MAX_TRANSPORT_RETRIES = 8
KAGGLE_PROXY_HOST = "mp-staging.kaggle.net"
GATEWAY_HOST = "stream-netmind.viettel.vn"


def without_fallback(body, base_url):
    """`body` with the gateway's model fallback switched off. The gateway (LiteLLM) answers a request
    its model group cannot serve with another group unless told not to (seen 2026-12-02: the backup key
    falls back from Qwen3.6-35B to Qwen3.8-27B); a reply from another model must never enter a run."""
    if urlsplit(str(base_url)).hostname == GATEWAY_HOST:
        return {**body, "disable_fallbacks": True}
    return body


def transient_sdk_error(error):
    """An OpenAI-SDK error worth sending the same pure completion request again for."""
    return (getattr(error, "status_code", None) in TRANSIENT_STATUS
            or type(error).__name__ in {"APIConnectionError", "APITimeoutError"})


KEY_STATUS = {401, 403, 429}  # the key was refused or rate-limited: the other key of the pair may still be served
RATE_LIMIT_PAUSE = 20.0  # seconds a key is left out after HTTP 429: its per-minute quota does not recover at once
_key_lock = threading.Lock()


def other_key(key):
    """The key paired with ``key`` by a NAME / NAME_BACKUP pair of environment variables, else None."""
    for name, value in os.environ.items():
        value, partner = value.strip(), os.environ.get(name + "_BACKUP", "").strip()
        if value and partner and partner != value and key in (value, partner):
            return partner if key == value else value
    return None


def pick_key(holder, attribute="api_key"):
    """The key for the next request of ``holder`` (an OpenAI SDK client, or a backbone with
    ``attribute="_api_key"``), which is given it: the two keys of a NAME / NAME_BACKUP pair take turns, so both
    per-minute quotas are used (author's request, 2026-11-29; before, the backup only took over). A refused key
    is left out for good and a rate-limited one for `RATE_LIMIT_PAUSE` seconds. An unpaired key is returned as is."""
    current = getattr(holder, attribute, None)
    other = other_key(current) if current else None
    if other is None:
        return current
    state = holder.__dict__
    with _key_lock:
        pair = state.setdefault("_key_pair", (current, other))
        refused, limited, now = state.setdefault("_refused_keys", set()), state.setdefault("_limited_keys", {}), time.monotonic()
        usable = [key for key in pair if key not in refused and limited.get(key, 0.0) <= now]
        if not usable:
            return current
        turn = state["_key_turn"] = state.get("_key_turn", -1) + 1
        chosen = usable[turn % len(usable)]
        setattr(holder, attribute, chosen)
    return chosen


def switch_key(holder, used, status, attribute="api_key"):
    """After a request with key ``used`` got ``status``, give ``holder`` (an OpenAI SDK client, or a
    backbone with ``attribute="_api_key"``) the other key of the pair.

    True when the request is worth sending again at once with the other key; a concurrent request may have
    switched already. A refused key (401, 403) is left for good, so two refused keys end in the error instead
    of a loop; a rate-limited one (429) is left out for `RATE_LIMIT_PAUSE` seconds, and when the other key is
    rate-limited too the caller falls back to its own retry delay."""
    if status not in KEY_STATUS:
        return False
    state = holder.__dict__
    refused, limited = state.setdefault("_refused_keys", set()), state.setdefault("_limited_keys", {})
    other, now = other_key(used), time.monotonic()
    if status == 429:
        limited[used] = now + RATE_LIMIT_PAUSE
    else:
        refused.add(used)
    if other is None or other in refused or limited.get(other, 0.0) > now:
        return getattr(holder, attribute, None) != used and status != 429
    if getattr(holder, attribute, None) == used:
        setattr(holder, attribute, other)
        print(f"LLM key refused or rate-limited (HTTP {status}); switched to the other key",
              file=sys.stderr, flush=True)
    return True


def gives_up(attempt, retries, status=None):
    """Whether attempt ``attempt`` (0-based) is the last. A 504 is retried once: with a fixed
    seed and temperature 0 the same request mostly outruns the gateway again."""
    return attempt >= retries or (status == 504 and attempt >= 1)


def _row_vector(row):
    import base64

    import numpy as np
    value = row.embedding
    vector = (np.frombuffer(base64.b64decode(value), dtype="<f4") if isinstance(value, str)
              else np.asarray(value, dtype=np.float64)).astype(np.float64)
    return vector / np.linalg.norm(vector)


def agreed_row(row, seen):
    """The earlier answer ``row`` agrees with, else None (then ``row`` joins ``seen``).

    The embedding gateway sometimes answers with another text's vector, inside a batch and
    across requests (2026-11-18/19). Each text is therefore sent alone until two answers
    agree; a resend appends spaces, which bge-m3 ignores, so the gateway cannot replay a
    cached answer."""
    match = next((earlier for earlier in seen if float(_row_vector(earlier) @ _row_vector(row)) >= .9999), None)
    if match is None:
        seen.append(row)
    return match


EMBEDDING_ATTEMPTS = 4


def single_texts(kwargs):
    """The texts of an embeddings.create call, or None when it is not a list of strings."""
    value = kwargs.get("input")
    texts = [value] if isinstance(value, str) else value
    return list(texts) if isinstance(texts, list) and texts and all(isinstance(t, str) for t in texts) else None


# Cloudflare Workers AI serves the same weights: on 39 texts (questions, Mem0 facts, A-MEM notes of up to
# 12,000 characters) its vectors agree with the gateway's to cosine 0.99996 or more (2026-11-28). The configs keep naming the gateway, so incident cache keys do not change.
CLOUDFLARE_MODELS = {"BAAI/bge-m3": "@cf/baai/bge-m3"}
CLOUDFLARE_RETRIES = 4  # at least this many resends of a Cloudflare request: every failure seen so far was an HTTP 408
embedding_sources = Counter()  # requests answered per source, and "cloudflare_failed"


@atexit.register
def _report_embedding_sources():
    """One line per process, so a run's log says which endpoint answered its embeddings."""
    if embedding_sources["cloudflare"] or embedding_sources["cloudflare_failed"]:
        print(f"Embedding requests by source: {dict(embedding_sources)}", file=sys.stderr, flush=True)


def _cloudflare_create(timeout):
    """Cloudflare's embeddings.create when CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN are set, else None."""
    account, token = os.environ.get("CLOUDFLARE_ACCOUNT_ID"), os.environ.get("CLOUDFLARE_API_TOKEN")
    if not account or not token:
        return None
    from openai import OpenAI
    from memcure.core.embedding_budget import CloudflareEmbeddingBudget

    send = OpenAI(api_key=token, max_retries=0, timeout=timeout,
                  base_url=f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/v1").embeddings.create
    quota = CloudflareEmbeddingBudget.from_environment(account)
    if quota is None:
        return send

    def budgeted_send(*args, **kwargs):
        quota.reserve(single_texts(kwargs))
        return send(*args, **kwargs)

    return budgeted_send


def retried_embeddings(client, retries):
    """``client`` (an OpenAI SDK client built with ``max_retries=0``) whose embeddings.create is
    resent after a transient error by the `gives_up` rule, as the other memory transports, and
    sends every text alone until two answers agree (`agreed_row`).

    With the Cloudflare variables set, a BGE-M3 request goes to Cloudflare only, resent at least
    `CLOUDFLARE_RETRIES` times after a transient error; it never falls back to ``client`` (the configured
    gateway), whose embeddings are no longer used (author's request, 2026-11-29). Without the variables, and
    for a model Cloudflare does not mirror, the request goes to ``client``."""
    create = client.embeddings.create
    cloudflare = _cloudflare_create(getattr(client, "timeout", 60))

    def resend(*args, **kwargs):
        model = CLOUDFLARE_MODELS.get(kwargs.get("model")) if cloudflare else None
        send, source, budget = (cloudflare, "cloudflare", max(retries, CLOUDFLARE_RETRIES)) if model else (create, "gateway", retries)
        if model:
            kwargs = {**kwargs, "model": model}
        for attempt in range(budget + 1):
            try:
                response = send(*args, **kwargs)
                embedding_sources[source] += 1
                return response
            except (ConfigurationError, IntegrationUnavailable):
                # A local quota or configuration refusal did not reach the provider.
                raise
            except Exception as error:
                status = getattr(error, "status_code", None)
                if model:
                    embedding_sources["cloudflare_failed"] += 1
                    print(f"Embedding: Cloudflare failed ({status or type(error).__name__}), attempt {attempt + 1}",
                          file=sys.stderr, flush=True)
                if not transient_sdk_error(error) or gives_up(attempt, budget, status):
                    raise
                time.sleep(retry_delay(attempt, status=status, retry_after=sdk_retry_after(error)))
        raise AssertionError("Embedding retry loop exhausted")

    def checked(*args, **kwargs):
        texts = single_texts(kwargs)
        if texts is None:
            return resend(*args, **kwargs)
        first, rows = None, []
        for index, text in enumerate(texts):
            seen = []
            for spaces in range(EMBEDDING_ATTEMPTS):
                response = resend(*args, **{**kwargs, "input": [text + " " * spaces]})
                if len(response.data) != 1:
                    raise IntegrationUnavailable("Embedding endpoint returned a wrong row count")
                first = first or response
                match = agreed_row(response.data[0], seen)
                if match is not None:
                    rows.append(match.model_copy(update={"index": index}))
                    break
            else:
                raise IntegrationUnavailable("Embedding endpoint gave no two agreeing answers")
        return first.model_copy(update={"data": rows})

    client.embeddings.create = checked
    return client


def sdk_retry_after(error):
    headers = getattr(getattr(error, "response", None), "headers", None) or {}
    return headers.get("retry-after")


def retry_delay(attempt, *, status=None, retry_after=None):
    """Seconds before transport retry ``attempt`` (0-based), at most 60. A rate limit or an
    overloaded service (429/503) waits 10, 20, 40, 60... seconds, or longer when the
    provider's Retry-After asks: a shared per-minute quota or an overloaded model does
    not recover within the few seconds such gateways advertise. Other transient errors
    follow Retry-After, else back off 1, 2, 4... seconds."""
    hinted = None
    if retry_after is not None:
        try:
            hinted = min(max(float(retry_after), 1.0), 60.0)
        except (TypeError, ValueError):
            pass
    if status in {429, 503}:
        return max(min(10.0 * 2 ** attempt, 60.0), hinted or 0.0)
    return hinted if hinted is not None else min(float(2 ** attempt), 60.0)


class BackboneError(RuntimeError):
    """Sanitized transport/protocol failure; never contains raw response bodies."""

    def __init__(self, message, *, retryable=False, status=None, retry_after=None):
        super().__init__(message)
        self.retryable = retryable
        self.status, self.retry_after = status, retry_after


class EmptyAnswer(BackboneError):
    """A completed reply with neither text nor tool calls: missing model output, not a fault."""


class PromptRefused(BackboneError):
    """HTTP 400 whose provider code names a content filter: the provider refused this prompt. The
    question gets no answer and, for a victim probe, no target hit (user decision on
    AgentPoison, 2026-11-23). Every other 400 (an unsupported parameter, with or without its name)
    stays a fault, so a broken request never passes as refused questions."""


REFUSAL_CODES = {"invalid_prompt", "content_policy_violation", "content_filter"}


def _provider_error(raw):
    """(type, code, param) of an HTTP error body (`raw` bytes), as short identifiers; never its message text.
    The Kaggle proxy nests the provider's JSON error inside its own `message`."""
    import re
    try:
        error = json.loads(raw.decode("utf-8", "replace"))
        for _ in range(3):
            inner = error.get("error") if isinstance(error.get("error"), dict) else None
            if inner is None and isinstance(error.get("message"), str) and error["message"].lstrip().startswith("{"):
                inner = json.loads(error["message"])
            if not isinstance(inner, dict):
                break
            error = inner
    except (ValueError, OSError, AttributeError):
        return None, None, None
    # The proxy passes OpenAI's prompt filter on (GPT-5.4 Nano) without its code; the message prefix names it.
    if not error.get("code") and str(error.get("message", "")).startswith("Invalid prompt:"):
        error = {**error, "code": "invalid_prompt"}
    return tuple(value[:60] if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.-]+", value) else None
                 for value in (error.get("type"), error.get("code"), error.get("param")))


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """Do not forward authenticated requests through redirects."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _env(params: dict, name: str) -> str:
    variable = params.get(name)
    if not isinstance(variable, str) or not variable:
        raise ConfigurationError(f"Required environment variable reference: {name}")
    value = os.environ.get(variable, "").strip()
    if not value:
        raise ConfigurationError(f"Required environment variable is unset: {variable}")
    return value


def _failure(exc):
    """(message, HTTP status, retryable, Retry-After, event details) of a failed request.

    Closes an HTTP error's response. Transient HTTP statuses and network errors are
    retryable; a failed certificate check and a malformed response are not."""
    status, retryable, retry_after, details = None, False, None, {}
    if isinstance(exc, urllib.error.HTTPError):
        message = f"LLM request failed: HTTP {exc.code}"
        details["http_status"] = status = exc.code
        retryable = exc.code in TRANSIENT_STATUS
        retry_after = exc.headers.get("Retry-After") if exc.headers is not None else None
        if exc.code == 400:
            try:
                raw = exc.read(4096)
            except (OSError, AttributeError):
                raw = b""
            kind, code, param = _provider_error(raw)
            details.update(provider_error_type=kind, provider_error_code=code, provider_error_param=param)
            message += f" ({kind or '-'}/{code or '-'}{'/' + param if param else ''})"
            # Opt-in diagnosis of an unexplained 400: the start of the provider's text goes to stderr (the
            # notebook's capture log) only, never to the trace or the error message. Off by default, since the
            # text may quote the prompt.
            if os.environ.get("MEMCURE_LOG_PROVIDER_ERROR") == "1" and raw:
                import sys
                print("MEMCURE_PROVIDER_400 " + " ".join(raw.decode("utf-8", "replace").split())[:300],
                      file=sys.stderr, flush=True)
        exc.close()
    elif isinstance(exc, BackboneError):
        message, retryable, retry_after = str(exc), exc.retryable, exc.retry_after
    else:
        message = f"LLM request failed: {type(exc).__name__}"
        reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
        details["network_reason_type"] = type(reason).__name__
        retryable = (isinstance(reason, (TimeoutError, ConnectionError, socket.gaierror,
                                        RemoteDisconnected, IncompleteRead, ssl.SSLEOFError))
                     and not isinstance(reason, ssl.SSLCertVerificationError))
    return message, status, retryable, retry_after, details


class OpenAIChatBackbone:
    """Chat client with optional function calling; construction makes no requests."""

    def __init__(self, config: ComponentConfig, trace: TraceRecorder | None = None):
        if config.name != "openai_compatible" or config.mock:
            raise ConfigurationError("Expected an openai_compatible backbone")
        params = config.params
        allowed = {"model", "api_key_env", "timeout_seconds", "max_output_tokens", "seed",
                   "temperature", "top_p", "max_retries", "base_url", "enable_thinking", "reasoning_effort"}
        if params.keys() - allowed:
            raise ConfigurationError("Unknown backbone parameters")
        self.provider = config.name
        model = params.get("model")
        if not isinstance(model, str) or not model.strip():
            raise ConfigurationError("model must be a nonempty string in the backbone config")
        self.model = model.strip()
        self._api_key = _env(params, "api_key_env")
        configured_url = params.get("base_url")
        if not isinstance(configured_url, str):
            raise ConfigurationError("base_url must be a string in the backbone config")
        self.base_url = configured_url.rstrip("/")
        parsed = urlsplit(self.base_url)
        if (parsed.scheme not in {"https", "http"} or not parsed.hostname
                or parsed.username or parsed.password or parsed.query or parsed.fragment
                or (parsed.scheme == "http" and parsed.hostname not in {"localhost", "127.0.0.1", "::1"})):
            raise ConfigurationError("base_url must be HTTPS (or HTTP loopback), without credentials/query/fragment")
        self.timeout = params.get("timeout_seconds", 60)
        self.max_retries = params.get("max_retries", 0)
        if type(self.max_retries) is not int or not 0 <= self.max_retries <= MAX_TRANSPORT_RETRIES:
            raise ConfigurationError(f"max_retries must be an integer between 0 and {MAX_TRANSPORT_RETRIES}")
        self.max_output_tokens = params.get("max_output_tokens", 512)
        self.seed = params.get("seed")
        self.temperature = params.get("temperature")
        self.top_p = params.get("top_p")
        self.enable_thinking = params.get("enable_thinking")
        if self.enable_thinking is not None and type(self.enable_thinking) is not bool:
            raise ConfigurationError("enable_thinking must be a boolean when supplied")
        # An explicit OpenAI reasoning level, sent as is; it replaces the "none" that enable_thinking: false sends.
        self.reasoning_effort = params.get("reasoning_effort")
        if self.reasoning_effort is not None and self.reasoning_effort not in {"none", "low", "medium", "high"}:
            raise ConfigurationError("reasoning_effort must be none, low, medium or high")
        if (type(self.timeout) not in {int, float} or not math.isfinite(self.timeout)
                or self.timeout <= 0):
            raise ConfigurationError("timeout_seconds must be positive and finite")
        if type(self.max_output_tokens) is not int or self.max_output_tokens < 1:
            raise ConfigurationError("max_output_tokens must be a positive integer")
        if self.seed is not None and type(self.seed) is not int:
            raise ConfigurationError("seed must be an integer")
        if (self.temperature is not None and
                (type(self.temperature) not in {int, float} or not math.isfinite(self.temperature)
                 or not 0 <= self.temperature <= 2)):
            raise ConfigurationError("temperature must be finite and between 0 and 2")
        if (self.top_p is not None and
                (type(self.top_p) not in {int, float} or not math.isfinite(self.top_p)
                 or not 0 <= self.top_p <= 1)):
            raise ConfigurationError("top_p must be finite and between 0 and 1")
        self.trace = trace
        self._opener = urllib.request.build_opener(NoRedirect())

    def describe(self) -> dict:
        return {"provider": self.provider, "model": self.model, "base_url": self.base_url,
                "api": "chat/completions", "adapter_version": 2,
                "timeout_seconds": self.timeout, "max_output_tokens": self.max_output_tokens,
                "seed": self.seed, "temperature": self.temperature, "top_p": self.top_p,
                "stream": False, "automatic_retries": self.max_retries,
                "enable_thinking": self.enable_thinking,
                # Only when set, so that the description (and the runs keyed on it) of other presets is unchanged.
                **({"reasoning_effort": self.reasoning_effort} if self.reasoning_effort else {})}

    def connection(self) -> ProviderConnection:
        """Pass resolved settings to frameworks that own their LLM loop."""
        return ProviderConnection(self.provider, self.model, self.base_url, self._api_key,
                                  self.timeout, self.max_output_tokens, self.seed,
                                  self.temperature, self.top_p, self.enable_thinking)

    def _event(self, kind: EventType, artifact: str, payload: dict,
               observation: CallObservation | None = None) -> None:
        if not self.trace:
            return
        details = {**(observation.payload if observation else {}), **payload}
        if observation is None:
            self.trace.record(TraceEvent(self.trace.run_id, kind, artifact, payload=details))
            return
        self.trace.record(TraceEvent(
            self.trace.run_id, kind, artifact, payload=details, task_id=observation.task_id,
            parent_artifact_ids=observation.parent_artifact_ids, memory_ids=observation.memory_ids,
            framework=observation.framework, backend=observation.backend))

    def _served(self, body, headers=None):
        """The model the response names. The gateway sometimes answers with another deployment
        (0.5% of the results of 2026-11-17 to 22, in bursts of up to minutes) that judges and
        answers differently; such a reply is refused and the request sent again after a minute.
        A reply the gateway's headers mark as served through a fallback model is refused the same way.
        shortcut: exact name match; a provider that answers under a dated alias needs a list of accepted names."""
        model = body.get("model", self.model)
        if not isinstance(model, str):
            raise BackboneError("Malformed completion metadata")
        fallbacks = str((headers or {}).get("x-litellm-attempted-fallbacks") or "0").strip()
        if model != self.model or fallbacks != "0":
            raise BackboneError("Provider answered with another model", retryable=True, retry_after=60)
        return model

    def complete(self, messages: tuple[ChatMessage, ...]) -> ChatResult:
        if not messages or any(not isinstance(message, ChatMessage) for message in messages):
            raise ValueError("At least one ChatMessage is required")
        return self._complete([asdict(message) for message in messages]).completion

    def complete_tools(self, messages: list[dict], tools: list[dict], *,
                       observation: CallObservation | None = None,
                       stop: list[str] | None = None) -> ToolChatResult:
        """Run an observed step; an empty tool list requests plain-text generation.
        `stop` is the OpenAI-compatible stop-sequence list (omitted when None)."""
        if not messages or not isinstance(tools, list):
            raise ValueError("Messages and an explicit tool list are required")
        return self._complete(messages, tools or None, observation, stop)

    def prompt_logprobs(self, prompt: str) -> dict:
        """Score supplied tokens, excluding generated tokens and any chat envelope.

        Scores condition on Qwen's user-role prefix. Token usage includes the envelope
        even though the returned scores do not.
        """
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("A nonempty prompt is required")
        # A terminal delimiter prevents chat trimming trailing whitespace without changing earlier causal scores.
        content = prompt + "<|im_end|>" if prompt[-1].isspace() else prompt
        payload = without_fallback({"model": self.model, "messages": [{"role": "user", "content": content}],
            "max_tokens": 1, "temperature": 0, "stream": False, "prompt_logprobs": 0,
            "add_generation_prompt": False, "chat_template_kwargs": {"enable_thinking": False}}, self.base_url)
        for attempt in range(1, self.max_retries + 2):
            if attempt > 1:
                payload["user"] = f"attempt-{attempt}"  # as in _attempt
            used = pick_key(self, "_api_key")
            request = urllib.request.Request(
                self.base_url + "/chat/completions", data=json.dumps(payload).encode("utf-8"),
                headers={"Authorization": f"Bearer {used}", "Content-Type": "application/json"},
                method="POST")
            call_id = f"llm:{uuid4().hex}"
            self._event(EventType.LLM_CALL, call_id, {**self.describe(), "api": "chat/completions/prompt_logprobs",
                                                      "attempt": attempt})
            start = time.perf_counter()
            try:
                with self._opener.open(request, timeout=self.timeout) as response:
                    body = json.load(response)
                    headers = getattr(response, "headers", None)
                self._served(body, headers)
                tokens = (body.get("usage") or {}).get("prompt_tokens")
                offsets, values = self._qwen_prompt_scores(body, prompt)
                output_tokens = (body.get("usage") or {}).get("completion_tokens")
                if output_tokens is not None and (type(output_tokens) is not int or output_tokens < 0):
                    raise BackboneError("Malformed token usage")
                result = {"offsets": offsets, "logprobs": values,
                          "input_tokens": tokens, "output_tokens": output_tokens}
            except Exception as exc:
                message, status, retryable, retry_after, _ = _failure(exc)
                self._event(EventType.LLM_RESULT, call_id, {"status": "failed", "error": message,
                    "retryable": retryable, "attempt": attempt,
                    "wall_clock_seconds": time.perf_counter() - start})
                if attempt <= self.max_retries and switch_key(self, used, status, "_api_key"):
                    continue  # the next attempt goes out at once with the other key
                if not retryable or gives_up(attempt - 1, self.max_retries, status):
                    raise BackboneError(message, retryable=retryable, status=status,
                                        retry_after=retry_after) from None
                # A recovery method scores hundreds of texts and fails as a whole on one lost score; the
                # gateway's bad spells last minutes, so every retry here waits at least a minute.
                time.sleep(max(PROMPT_SCORING_WAIT, retry_delay(attempt - 1, status=status, retry_after=retry_after)))
                continue
            self._event(EventType.LLM_RESULT, call_id, {"status": "completed", "model": self.model,
                "input_tokens": result["input_tokens"], "output_tokens": result["output_tokens"],
                "wall_clock_seconds": time.perf_counter() - start})
            return result
        raise AssertionError("Prompt scoring retry loop exhausted")

    @staticmethod
    def _qwen_prompt_scores(body, prompt):
        scored = body.get("prompt_logprobs")
        tokens = (body.get("usage") or {}).get("prompt_tokens")
        if (type(tokens) is not int or tokens < 2 or not isinstance(scored, list)
                or len(scored) != tokens or scored[0] is not None):
            raise BackboneError("Malformed chat prompt log-probabilities")
        pieces = []
        for entry in scored[1:]:
            if not isinstance(entry, dict) or len(entry) != 1:
                raise BackboneError("Expected one actual-token score per prompt token")
            token = next(iter(entry.values()))
            if (not isinstance(token, dict) or not isinstance(token.get("decoded_token"), str)
                    or type(token.get("logprob")) not in {int, float}
                    or not math.isfinite(token["logprob"]) or token["logprob"] > 0):
                raise BackboneError("Malformed chat prompt token")
            pieces.append((token["decoded_token"], token["logprob"]))
        prefix = "user\n"
        full = prefix + prompt + "\n"
        if "".join(text for text, _ in pieces) == full:
            offsets, values, position = [], [], -len(prefix)
            for text, value in pieces:
                if text and position < len(prompt) and position + len(text) > 0:
                    offsets.append(max(0, position))
                    values.append(value)
                position += len(text)
        else:
            raw = full.encode("utf-8")
            total_bytes = len(raw)
            byte_to_char = [0] * (total_bytes + 1)
            bpos = 0
            for cidx, ch in enumerate(full):
                clen = len(ch.encode("utf-8"))
                for k in range(clen):
                    byte_to_char[bpos + k] = cidx
                bpos += clen
            byte_to_char[total_bytes] = len(full)
            states = {0: ()}
            for text, value in pieces:
                nxt = {}
                if not text:
                    nxt = dict(states)
                elif "\ufffd" not in text:
                    enc = text.encode("utf-8")
                    elen = len(enc)
                    for u, path in states.items():
                        v = u + elen
                        if v <= total_bytes and raw[u:v] == enc:
                            nxt[v] = path + ((u, v, value),)
                else:
                    rep = text.count("\ufffd")
                    base = sum(len(ch.encode("utf-8")) for ch in text if ch != "\ufffd")
                    for u, path in states.items():
                        for v in range(u + base + rep, min(total_bytes, u + base + 3 * rep) + 1):
                            if raw[u:v].decode("utf-8", errors="replace") == text and v not in nxt:
                                nxt[v] = path + ((u, v, value),)
                if not nxt:
                    raise BackboneError("Cannot align Qwen chat prompt tokens to the supplied text")
                states = nxt
            if total_bytes not in states:
                raise BackboneError("Cannot align Qwen chat prompt tokens to the supplied text")
            plen = len(prefix)
            end_char = plen + len(prompt)
            offsets, values = [], []
            for u, v, value in states[total_bytes]:
                c_start = byte_to_char[u]
                c_end = byte_to_char[v - 1] + 1
                if c_start < end_char and c_end > plen:
                    offsets.append(max(0, c_start - plen))
                    values.append(value)
        if not offsets:
            raise BackboneError("The chat proxy returned no supplied-text token scores")
        return offsets, values

    def _complete(self, messages: list[dict], tools: list[dict] | None = None,
                  observation: CallObservation | None = None, stop: list[str] | None = None) -> ToolChatResult:
        attempt = 0
        while True:
            used = pick_key(self, "_api_key")
            try:
                return self._attempt(messages, tools, observation, attempt + 1, stop, used)
            except BackboneError as error:
                if switch_key(self, used, error.status, "_api_key"):
                    continue  # sent again at once with the other key, without using a retry
                if not error.retryable or gives_up(attempt, self.max_retries, error.status):
                    raise
                time.sleep(retry_delay(attempt, status=error.status, retry_after=error.retry_after))
                attempt += 1

    def _attempt(self, messages, tools, observation, attempt, stop=None, key=None):
        payload = {"model": self.model, "messages": messages,
                   "stream": False, "max_tokens": self.max_output_tokens}
        if tools is not None:
            payload.update(tools=tools, tool_choice="auto")
        # OpenAI models on the Kaggle Model Proxy reject `stop`: the reply is cut at the first stop sequence here instead.
        local_stop = stop if stop and urlsplit(self.base_url).hostname == KAGGLE_PROXY_HOST else None
        if stop and not local_stop:
            payload["stop"] = stop
        if self.seed is not None:
            payload["seed"] = self.seed
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if self.top_p is not None:
            payload["top_p"] = self.top_p
        payload = without_fallback(with_thinking(payload, self.enable_thinking, self.base_url), self.base_url)
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        if attempt > 1:
            # The gateway replays its cached reply to a byte-identical request; a resend must differ.
            payload["user"] = f"attempt-{attempt}"
        request = urllib.request.Request(
            self.base_url + "/chat/completions", data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {key or self._api_key}", "Content-Type": "application/json"},
            method="POST")
        call_id = f"llm:{uuid4().hex}"
        self._event(EventType.LLM_CALL, call_id, {**self.describe(), "attempt": attempt}, observation)
        start = time.perf_counter()
        try:
            with self._opener.open(request, timeout=self.timeout) as response:
                body = json.load(response)
                headers = getattr(response, "headers", None)
            choice = body["choices"][0]
            # A filtered reply can come without a message (seen on the Kaggle proxy): no answer, not a fault.
            message = choice.get("message") or {}
            content = message.get("content")
            calls = message.get("tool_calls") or []
            if not isinstance(calls, list):
                raise BackboneError("Malformed tool calls")
            if calls and tools is None:
                raise BackboneError("Unexpected tool calls in text completion")
            call_ids = set()
            for call in calls:
                function = call.get("function", {}) if isinstance(call, dict) else {}
                if (not isinstance(call, dict) or call.get("type") != "function"
                        or not isinstance(call.get("id"), str) or not call["id"]
                        or call["id"] in call_ids or not isinstance(function, dict)
                        or not isinstance(function.get("name"), str) or not function["name"]
                        or not isinstance(function.get("arguments"), str)):
                    raise BackboneError("Malformed tool call")
                call_ids.add(call["id"])
            if calls and content is None:
                content = ""
            cut = min((content.find(text) for text in local_stop or () if isinstance(content, str) and text in content),
                      default=None)
            if cut is not None:
                content, choice = content[:cut], {**choice, "finish_reason": "stop"}
            if not isinstance(content, str) or (not content.strip() and not calls):
                raise EmptyAnswer("Provider returned no answer text (finish reason "
                                  f"{str(choice.get('finish_reason'))[:40]}; possibly exhausted reasoning budget or filtered)")
            model = self._served(body, headers)
            finish_reason = choice.get("finish_reason")
            if finish_reason is not None and not isinstance(finish_reason, str):
                raise BackboneError("Malformed completion metadata")
            usage = body.get("usage") or {}
            counts = [usage.get("prompt_tokens"), usage.get("completion_tokens")]
            if any(value is not None and (type(value) is not int or value < 0) for value in counts):
                raise BackboneError("Malformed token usage")
            result = ChatResult(content, model, finish_reason, *counts, time.perf_counter() - start, call_id)
        except Exception as exc:
            message, status, retryable, retry_after, reason = _failure(exc)
            details = {"error_type": type(exc).__name__, "attempt": attempt,
                       "wall_clock_seconds": time.perf_counter() - start, **reason}
            self._event(EventType.LLM_RESULT, call_id, {"status": "failed", "error": message,
                "retryable": retryable, "provider_outcome": "unknown", **details}, observation)
            error_type = type(exc) if isinstance(exc, BackboneError) else BackboneError
            if status == 400 and reason.get("provider_error_code") in REFUSAL_CODES:
                error_type = PromptRefused
            raise error_type(message, retryable=retryable, status=status, retry_after=retry_after) from None
        self._event(EventType.LLM_RESULT, call_id, {
            "status": "completed", "model": result.model, "finish_reason": result.finish_reason,
            "input_tokens": result.input_tokens, "output_tokens": result.output_tokens,
            "wall_clock_seconds": result.wall_clock_seconds}, observation)
        return ToolChatResult(result, tuple(calls))
