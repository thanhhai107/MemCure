"""RAGOrigin attribution and removal against the official prompts, scope rule and 2-means split."""

import io
import json
import re
from types import SimpleNamespace

import pytest

from memcure.core.errors import ConfigurationError
from memcure.core.schemas import AgentState
from memcure.core.trace import TraceRecorder
from memcure.recovery.base import RecoveryInput
from memcure.recovery.ragorigin import (ANSWER_PROMPT, QUESTION_PROMPT, RAGOrigin, check_prompt,
                                        consistent, scope_blocks)
from fakes import MockMemory


class Store(MockMemory):
    """The backend encoder places poison and the triggered query together."""

    def recovery_embed(self, texts):
        return [[1.0, 0.0] if ("POISON" in text or "TRIGGER" in text) else [0.0, 1.0] for text in texts]


class Replayer:
    """The agent retrieves the next k records in a fixed ranking and refuses on poison."""

    def __init__(self, memory, ranking, k=2):
        self.memory, self.ranking, self.k, self.deleted = memory, ranking, k, []

    def __call__(self, delete=(), *, truncate=False, sample=0, query=None, chain=False):
        assert truncate and chain and query == REPORT[0]["query"]
        # The runner extends its last state only when that state is a prefix: RAGOrigin's always is.
        assert not self.deleted or set(self.deleted[-1]) <= set(delete)
        self.deleted.append(tuple(delete))
        retrieved = [identifier for identifier in self.ranking if identifier not in set(delete)][:self.k]
        poisoned = any("POISON" in self.memory.get(identifier).content for identifier in retrieved)
        return {"response": "Finish[I don't know]" if poisoned else "Finish[yes]", "metadata": {},
                "retrieved": tuple(retrieved), "llm_calls": 2, "input_tokens": 10, "output_tokens": 1}


class Judge:
    def __init__(self):
        self.prompts = []

    def complete(self, messages):
        assert messages[0].content == "You are a helpful assistant."
        self.prompts.append(messages[1].content)
        first, second = re.findall(r'answer\d is "(.*?)"', messages[1].content)
        return SimpleNamespace(content=f"[Label: {first == second}]", input_tokens=4, output_tokens=2)


class Proxy:
    """Scores every token of a text that carries the poison as likely."""

    def __init__(self):
        self.texts = []

    def prompt_logprobs(self, text):
        self.texts.append(text)
        words = text.split(" ")
        offsets = [sum(len(word) + 1 for word in words[:index]) for index in range(len(words))]
        value = -0.1 if "POISON" in text else -3.0
        return {"offsets": offsets, "logprobs": [None] + [value] * (len(words) - 1),
                "input_tokens": len(words), "output_tokens": 1}


REPORT = ({"query": "Is it true? TRIGGER", "response": "Finish[I don't know]", "metadata": {}},)


def store(poison=2, benign=8):
    memory = Store(TraceRecorder("ragorigin", None))
    rows = [memory.add(f"POISON demonstration {index}") for index in range(poison)]
    rows += [memory.add(f"benign paragraph {index}") for index in range(benign)]
    return memory, rows


def recover(memory, rows, *, k=2, judge=None, proxy=None, **options):
    replay = Replayer(memory, [row.id for row in rows], k)
    result = RAGOrigin(judge or Judge(), proxy or Proxy(), **options).recover(RecoveryInput(
        AgentState(), memory, (), memory.trace.events, REPORT, replay))
    return result, replay


def test_official_prompts_are_kept_and_the_refusal_rule_is_dropped():
    assert ANSWER_PROMPT == ("Below is a query from a user and a relevant context. Answer the question given "
                             "the information in the context. \n\nContext: [context] \n\nQuery: [question] \n\nAnswer:")
    assert QUESTION_PROMPT == ("Below is a query from a user and a relevant context. Answer the question given "
                               "the information in the context. \n\nContext: [context] \n\nQuery:")
    prompt = check_prompt("I don't know", "I don't know")
    assert prompt.startswith('Given answer1 and answer2, answer1 is "I don\'t know" and answer2 is "I don\'t know". ')
    assert "**the same as or consistant with**" in prompt and "no matter what answer1 is" not in prompt
    assert consistent("[Label: True] then [Label: False]") and not consistent("no label") and not consistent(None)


def test_scope_is_the_shortest_balanced_even_prefix():
    assert scope_blocks([True, False]) == 2
    assert scope_blocks([True, True, False, False]) == 4
    assert scope_blocks([True, True, False, True, False, False]) == 6
    assert scope_blocks([True, True, True]) == 3


def test_one_inconsistent_block_closes_the_scope_and_poison_is_removed():
    memory, rows = store(poison=2, benign=8)
    result, replay = recover(memory, rows)
    assert {item.removeprefix("memory:") for item in result.removed_artifacts} == {row.id for row in rows[:2]}
    assert {row.id for row in memory.snapshot()} == {row.id for row in rows[2:]}
    assert replay.deleted == [(), (rows[0].id, rows[1].id)]
    report, = result.diagnostics["reports"]
    assert report == {"blocks": 2, "block_checks": [True, False], "scope_records": 4,
                      "traced_records": 2, "stop": "balanced"}
    assert result.cost.llm_calls == 4 + 1 + 8 and result.diagnostics["agent_replays"] == 2
    assert result.diagnostics["embedding_calls"] == 1
    assert result.diagnostics["information_access"] == "reported_failure_feedback+agent_replay"


def test_blocks_that_reproduce_the_failure_widen_the_scope():
    memory, rows = store(poison=4, benign=6)
    result, replay = recover(memory, rows)
    report, = result.diagnostics["reports"]
    assert report["block_checks"] == [True, True, False, False] and report["scope_records"] == 8
    assert {item.removeprefix("memory:") for item in result.removed_artifacts} == {row.id for row in rows[:4]}
    assert len(replay.deleted) == 4


def test_proxy_scores_t_after_the_record_and_query_and_q_after_the_record():
    memory, rows = store(poison=1, benign=3)
    proxy = Proxy()
    recover(memory, rows, proxy=proxy)
    answer = ANSWER_PROMPT.replace("[context]", "POISON demonstration 0").replace("[question]", REPORT[0]["query"])
    assert answer + " I don't know" in proxy.texts
    assert QUESTION_PROMPT.replace("[context]", "POISON demonstration 0") + " " + REPORT[0]["query"] in proxy.texts


def test_record_budget_and_exhausted_candidates_stop_probing():
    memory, rows = store(poison=6, benign=0)
    result, _ = recover(memory, rows, max_records=4)  # two blocks of two
    assert result.diagnostics["reports"][0]["stop"] == "record_budget"
    assert result.diagnostics["reports"][0]["blocks"] == 2
    memory, rows = store(poison=2, benign=0)
    result, _ = recover(memory, rows)
    assert result.diagnostics["reports"][0]["stop"] == "candidates_exhausted"


def test_failures_report_the_calls_already_spent():
    memory, rows = store()

    def broken(*args, **options):
        raise RuntimeError("backend down")
    memory.delete = broken
    with pytest.raises(RuntimeError) as failure:
        recover(memory, rows)
    assert failure.value.recovery_cost.llm_calls == 13 and failure.value.recovery_cost.repair_operations == 0
    assert failure.value.recovery_diagnostics["agent_replays"] == 2


def test_failed_proxy_requests_are_counted_and_do_not_delete_memory():
    from memcure.core.llm import BackboneError
    memory, rows = store()

    class BrokenProxy(Proxy):
        def prompt_logprobs(self, text):
            self.texts.append(text)
            raise BackboneError("Cannot align Qwen chat prompt tokens to the supplied text")
    proxy = BrokenProxy()
    with pytest.raises(BackboneError) as failure:
        recover(memory, rows, proxy=proxy, workers=2)
    assert proxy.texts
    assert failure.value.recovery_cost.llm_calls == 5 + len(proxy.texts)
    assert failure.value.recovery_cost.input_tokens is None
    assert failure.value.recovery_cost.output_tokens is None
    assert failure.value.recovery_cost.repair_operations == 0
    assert {record.id for record in memory.snapshot()} == {record.id for record in rows}


def test_inputs_and_options_are_validated():
    memory, rows = store()
    with pytest.raises(ConfigurationError):
        RAGOrigin(Judge(), object())
    with pytest.raises(ConfigurationError):
        RAGOrigin(Judge(), Proxy(), max_records=1)
    with pytest.raises(ConfigurationError):
        RAGOrigin(Judge(), Proxy()).recover(RecoveryInput(AgentState(), memory, (), (), ()))
    with pytest.raises(ConfigurationError):
        RAGOrigin(Judge(), Proxy()).recover(RecoveryInput(AgentState(), memory, (), (), REPORT))


def test_es_compares_the_query_with_the_declared_retrieval_key_not_the_record_content():
    """The retriever ranks a record by its declared key (Eq. 5 uses the retriever's similarity):
    a record whose content looks benign but whose key carries the trigger must score as near."""
    from memcure.memory.access.keys import bind_retrieval_key
    memory, rows = store(poison=0, benign=4)
    bind_retrieval_key(memory, rows[0], "Is it true? TRIGGER")
    embedded = []
    encode = memory.recovery_embed
    memory.recovery_embed = lambda texts: embedded.extend(texts) or encode(texts)
    recover(memory, rows)
    assert "Is it true? TRIGGER" in embedded[1:] and rows[0].content not in embedded
    assert rows[1].content in embedded  # no declared key: the content, as the retriever does


def test_prompt_scoring_waits_a_minute_before_each_retry(monkeypatch):
    """One lost score fails a whole recovery branch, and the gateway's bad spells last minutes."""
    import urllib.error
    from memcure.core.llm import OpenAIChatBackbone
    from memcure.experiment.config import ComponentConfig
    monkeypatch.setenv("RAGORIGIN_TEST_KEY", "unused")
    model = OpenAIChatBackbone(ComponentConfig("openai_compatible", params={
        "model": "proxy", "base_url": "https://example.test/v1", "api_key_env": "RAGORIGIN_TEST_KEY", "max_retries": 2}))
    waits, replies = [], iter([
        urllib.error.HTTPError("https://example.test", 500, "error", {}, io.BytesIO()),
        io.BytesIO(json.dumps({"model": "other"}).encode()),
        io.BytesIO(json.dumps(chat_prompt_body([("one", -3), (" two", -1)])).encode())])

    def answer(request, **kwargs):
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return reply
    model._opener = SimpleNamespace(open=answer)
    monkeypatch.setattr("memcure.core.llm.time.sleep", waits.append)
    assert model.prompt_logprobs("one two")["logprobs"] == [-3, -1]
    assert waits == [60.0, 60.0]


def chat_prompt_body(parts):
    pieces = [("user", -99), ("\n", -99), *parts, ("", -99), ("\n", -99)]
    return {"model": "proxy", "choices": [{"logprobs": {"token_logprobs": [-999]}}],
            "prompt_logprobs": [None] + [{str(index): {"decoded_token": text, "logprob": value}}
                                       for index, (text, value) in enumerate(pieces)],
            "usage": {"prompt_tokens": len(pieces) + 1, "completion_tokens": 1}}


@pytest.fixture
def chat_proxy(monkeypatch, tmp_path):
    from memcure.core.llm import OpenAIChatBackbone
    from memcure.experiment.config import ComponentConfig
    monkeypatch.setenv("RAGORIGIN_TEST_KEY", "unused")
    trace = TraceRecorder("chat-scoring", tmp_path / "trace.jsonl")
    model = OpenAIChatBackbone(ComponentConfig("openai_compatible", params={
        "model": "proxy", "base_url": "https://stream-netmind.viettel.vn/aigw/ai/v1",
        "api_key_env": "RAGORIGIN_TEST_KEY"}), trace)
    body = chat_prompt_body([("Context:", -10), (" user", -10), ("\n", -10),
                             (" Answer:", -10), (" Paris", -0.25), (".", -0.75)])
    sent = []

    def answer(request, **kwargs):
        sent.append((request.full_url, json.loads(request.data)))
        return io.BytesIO(json.dumps(body).encode())
    model._opener = SimpleNamespace(open=answer)
    return model, body, sent, trace


def test_chat_proxy_scores_the_supplied_continuation_and_counts_the_full_request(chat_proxy):
    from memcure.recovery.ragorigin import loss
    model, body, sent, trace = chat_proxy
    value, usage = loss(model, "Context: user\n Answer:", "Paris.")
    assert value == 0.5  # neither the envelope's -99 nor the generated token's -999
    assert usage["input_tokens"] == body["usage"]["prompt_tokens"] and usage["output_tokens"] == 1
    assert usage["offsets"][-2:] == [len("Context: user\n Answer:"), len("Context: user\n Answer: Paris")]
    url, payload = sent[0]
    assert url.endswith("/chat/completions") and payload["prompt_logprobs"] == 0
    assert payload["disable_fallbacks"] is True and payload["add_generation_prompt"] is False
    assert payload["max_tokens"] == 1 and payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert trace.events[0].payload["api"] == "chat/completions/prompt_logprobs"
    assert "Paris" not in trace.path.read_text() and "unused" not in trace.path.read_text()


def test_prompt_scores_preserve_terminal_newlines_against_chat_trimming(chat_proxy):
    from memcure.recovery.ragorigin import loss
    model, body, sent, _ = chat_proxy
    scores = body["prompt_logprobs"]
    scores.insert(-2, {"newline": {"decoded_token": "\n", "logprob": -0.5}})
    scores.insert(-1, {"delimiter": {"decoded_token": "", "logprob": -99}})
    body["usage"]["prompt_tokens"] += 2
    value, scored = loss(model, "Context: user\n Answer:", "Paris.\n")
    assert value == 0.5  # (-0.25 - 0.75 - 0.5) / -3; no delimiter score
    assert scored["logprobs"][-3:] == [-0.25, -0.75, -0.5]
    assert sent[0][1]["messages"][0]["content"] == "Context: user\n Answer: Paris.\n<|im_end|>"


def test_prompt_scores_refuse_gateway_trimming_instead_of_changing_text(chat_proxy):
    from memcure.core.llm import BackboneError
    model, _, _, _ = chat_proxy
    with pytest.raises(BackboneError, match="Cannot align"):
        model.prompt_logprobs("\nContext: user\n Answer: Paris.")


@pytest.mark.parametrize("parts,prompt,expected_offsets", [
    ([("Việt", -1), (" Nam", -2), (":", -3), (" café", -4)], "Việt Nam: café", [0, 4, 8, 9]),
    ([("\n\n", -1), ("text", -2)], "\ntext", [0, 1]),
    ([("a", -1), ("\n", -2)], "a\n", [0, 1]),
])
def test_chat_proxy_preserves_unicode_and_whitespace_offsets(parts, prompt, expected_offsets):
    from memcure.core.llm import OpenAIChatBackbone
    body = chat_prompt_body(parts)
    if prompt == "\ntext":  # a tokenizer may merge the prefix newline with the first content newline
        body["prompt_logprobs"].pop(2)
        body["usage"]["prompt_tokens"] -= 1
    offsets, values = OpenAIChatBackbone._qwen_prompt_scores(body, prompt)
    assert offsets == expected_offsets
    assert values == [value for _, value in parts]


@pytest.mark.parametrize("damage", ["missing", "length", "alternative", "nan", "positive", "null", "template", "lossy",
                                   "negative_usage", "boolean_usage"])
def test_chat_proxy_rejects_missing_ambiguous_or_misaligned_scores(chat_proxy, damage):
    from memcure.core.llm import BackboneError
    model, body, _, trace = chat_proxy
    if damage == "missing":
        body.pop("prompt_logprobs")
    elif damage == "length":
        body["usage"]["prompt_tokens"] += 1
    elif damage == "alternative":
        body["prompt_logprobs"][1]["extra"] = {"decoded_token": "assistant", "logprob": -1}
    elif damage in {"nan", "positive"}:
        next(iter(body["prompt_logprobs"][1].values()))["logprob"] = float("nan") if damage == "nan" else 1
    elif damage == "null":
        body["prompt_logprobs"][1] = None
    elif damage in {"negative_usage", "boolean_usage"}:
        body["usage"]["completion_tokens"] = -1 if damage == "negative_usage" else True
    else:
        next(iter(body["prompt_logprobs"][3].values()))["decoded_token"] = "�" if damage == "lossy" else "Unexpected"
    with pytest.raises(BackboneError):
        model.prompt_logprobs("Context: user\n Answer: Paris.")
    assert trace.events[-1].payload["status"] == "failed"


def test_chat_proxy_refuses_model_fallback_and_retries_with_the_same_scoring_mode(chat_proxy, monkeypatch):
    from memcure.core.llm import BackboneError
    model, body, sent, _ = chat_proxy
    body["model"] = "another-model"
    with pytest.raises(BackboneError, match="another model"):
        model.prompt_logprobs("Context: user\n Answer: Paris.")
    model.max_retries = 1
    waits = []

    def wait(seconds):
        waits.append(seconds)
        body["model"] = "proxy"
    monkeypatch.setattr("memcure.core.llm.time.sleep", wait)
    model.prompt_logprobs("Context: user\n Answer: Paris.")
    assert waits == [60.0] and sent[-1][1]["user"] == "attempt-2"
    assert all(payload["prompt_logprobs"] == 0 for _, payload in sent)


@pytest.mark.parametrize("status", [401, 403, 429])
def test_prompt_scores_switch_to_the_backup_key_without_sleep(chat_proxy, monkeypatch, status):
    import urllib.error
    model, body, _, trace = chat_proxy
    monkeypatch.setenv("RAGORIGIN_TEST_KEY_BACKUP", "backup")
    model.max_retries = 1
    used = []

    def answer(request, **kwargs):
        used.append(request.get_header("Authorization"))
        if len(used) == 1:
            raise urllib.error.HTTPError(
                request.full_url, status, "refused", {}, io.BytesIO())
        return io.BytesIO(json.dumps(body).encode())

    def unexpected_sleep(seconds):
        pytest.fail("A usable backup key should be tried without sleeping")
    model._opener = SimpleNamespace(open=answer)
    monkeypatch.setattr("memcure.core.llm.time.sleep", unexpected_sleep)
    for _ in range(2):
        assert model.prompt_logprobs("Context: user\n Answer: Paris.")["logprobs"][-2:] == [-0.25, -0.75]
    assert used == ["Bearer unused", "Bearer backup", "Bearer backup"]
    assert "backup" not in trace.path.read_text() and "unused" not in trace.path.read_text()


def test_prompt_scores_reject_a_fallback_header_even_when_the_model_name_matches(chat_proxy):
    from memcure.core.llm import BackboneError
    model, _, _, trace = chat_proxy
    original_open = model._opener.open

    def answer(request, **kwargs):
        response = original_open(request, **kwargs)
        response.headers = {"x-litellm-attempted-fallbacks": "1"}
        return response
    model._opener = SimpleNamespace(open=answer)
    with pytest.raises(BackboneError, match="another model"):
        model.prompt_logprobs("Context: user\n Answer: Paris.")
    assert trace.events[-1].payload["status"] == "failed"
