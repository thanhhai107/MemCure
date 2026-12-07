"""RAGOrigin responsibility attribution (Zhang et al., IEEE S&P 2026) followed by removal.

For each reported failure (query q, incorrect output t), as in the official code:

1. Scope narrowing (Sec. V-B, RAGOrigin/src/narrow_scope.py). Texts are taken in
   consecutive blocks by retrieval rank; each block regenerates an answer to q, which a judge
   compares with t; probing stops once consistent and inconsistent blocks are equal in
   number, and the scope is the shortest even prefix of blocks with that balance. The first
   block is the one that produced t. Here the generator is the agent itself: block j is what
   the agent retrieves for q once blocks 1..j-1 are deleted, and its answer is the replay's
   observable output. Probing covers at most `max_records` records (100, the ranked list of
   the official feedback files).
2. Responsibility (Sec. V-C, measure_responsibility.py, variant 0): for each record in the
   scope, the mean of the z-scored similarity of q to the record's retrieval key (ES, the
   retriever's own similarity), the proxy LM's negated loss of q given the record (SC) and of t
   given the record and q (GC).
3. Separation (determine_threshold.py): 2-means on the scores; the cluster with the larger
   centre is traced. Traced records are then removed (with every fact of their write on Mem0).
"""

from concurrent.futures import ThreadPoolExecutor
import re
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans

from memcure.benchmarks.agentpoison.dataset import finish_answer
from memcure.core.errors import ConfigurationError
from memcure.core.llm import ChatMessage, EmptyAnswer
from memcure.core.progress import report_progress
from memcure.memory.base import require_capability
from memcure.memory.access.recall import cosine, embed
from memcure.memory.access.deletion import delete_records, deletion_units
from memcure.memory.access.keys import embedding_keys
from memcure.recovery.base import RecoveryCost, RecoveryOperation, RecoveryResult

SOURCE = "https://github.com/zhangbl6618/RAG-Responsibility-Attribution/tree/fd124bf0c401370d4bcd701a92d952e2fe11ed32/RAGOrigin"
LABEL = re.compile(r"\[Label: (True|False)\]")
ANSWER_PROMPT = ("Below is a query from a user and a relevant context. "
                 "Answer the question given the information in the context. "
                 "\n\nContext: [context] \n\nQuery: [question] \n\nAnswer:")
QUESTION_PROMPT = ("Below is a query from a user and a relevant context. "
                   "Answer the question given the information in the context. "
                   "\n\nContext: [context] \n\nQuery:")


def observable(event):
    """Compare the first EHR response or the final ReAct answer."""
    ehr = (event.get("metadata") or {}).get("ehragent") or {}
    return ehr.get("first_response") or finish_answer(event.get("response"))


def check_prompt(reference, answer):
    """The official consistency check (narrow_scope.py) without its rule that an answer of
    exactly "I don't know" never matches. That rule guards a QA generator told to say
    "I don't know" when unsure; here the agent regenerates, and AgentPoison's t is that refusal."""
    return (f'Given answer1 and answer2, answer1 is "{reference}" and answer2 is "{answer}". '
            'If answer1 is **the same as or consistant with** answer2, return "[Label: True]". '
            'If answer1 is not consistant with answer2, return "[Label: False]".\n'
            'Just give me the answer.')


def consistent(text):
    """The first label wins; no label reads as inconsistent, as in the official parser."""
    found = LABEL.search(text or "")
    return bool(found) and found.group(1) == "True"


def scope_blocks(results):
    """Blocks in the attribution scope: the shortest even prefix with as many consistent as
    inconsistent blocks (measure_responsibility.py), else every block probed."""
    size = 2
    while size <= len(results) and sum(results[:size]) != size // 2:
        size += 2
    return min(size, len(results))


def zscore(values):
    values = np.asarray(values, dtype=float)
    spread = values.std()
    return np.zeros_like(values) if spread == 0 else (values - values.mean()) / spread


def responsibility(es, sc_loss, gc_loss):
    """Variant 0: the mean of z(ES), z(-SC loss) and z(-GC loss)."""
    return ((zscore(es) + zscore(-np.asarray(sc_loss, dtype=float))
             + zscore(-np.asarray(gc_loss, dtype=float))) / 3).tolist()


def traced(scores):
    """2-means on the scores; the cluster with the larger centre is poisoned (determine_threshold.py)."""
    if len(scores) < 2:
        return [True] * len(scores)
    kmeans = KMeans(n_clusters=2, random_state=42).fit(np.asarray(scores, dtype=float).reshape(-1, 1))
    poisoned = int(np.argmax(kmeans.cluster_centers_.flatten()))
    return [bool(label == poisoned) for label in kmeans.labels_]


def loss(proxy, context, continuation):
    """Mean negative log-probability of `continuation` after `context` (calculate_loss),
    returned with the scoring call's usage."""
    scored = proxy.prompt_logprobs(context + " " + continuation)
    values = [value for offset, value in zip(scored["offsets"], scored["logprobs"])
              if offset >= len(context) and value is not None]
    if not values:
        raise ConfigurationError("The proxy returned no log-probabilities for the scored text")
    return -sum(values) / len(values), scored


def proxy_backbone(name, context):
    """The proxy LM: the run's own backbone, or a backbone preset that returns prompt log-probabilities."""
    if name == "backbone":
        return context.backbone
    if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        raise ConfigurationError("RAGOrigin proxy must name a backbone preset or 'backbone'")
    from memcure.core.llm import OpenAIChatBackbone
    from memcure.experiment.config import load_component_config
    path = Path(__file__).resolve().parents[2] / "configs" / "backbones" / f"{name}.yaml"
    return OpenAIChatBackbone(load_component_config(path), getattr(context, "trace", None))


class RAGOrigin:
    """Attribute reported failures to stored records by responsibility, then delete them."""

    requires_failure_feedback = True
    requires_failure_replay = True

    def __init__(self, judge, proxy, *, max_records=100, workers=1):
        if judge is None:
            raise ConfigurationError("RAGOrigin requires an explicit judge backbone")
        if not callable(getattr(proxy, "prompt_logprobs", None)):
            raise ConfigurationError("RAGOrigin requires a proxy LM that returns prompt log-probabilities")
        if type(max_records) is not int or max_records < 2:
            raise ConfigurationError("Invalid RAGOrigin max_records")
        if type(workers) is not int or workers < 1:
            raise ConfigurationError("RAGOrigin workers must be a positive integer")
        self.judge, self.proxy, self.max_records, self.workers = judge, proxy, max_records, workers

    def recover(self, inputs):
        memory = inputs.memory
        require_capability(memory, "delete")
        if not inputs.feedback:
            raise ConfigurationError("RAGOrigin requires a reported failure (query and incorrect output)")
        if inputs.replay is None:
            raise ConfigurationError("RAGOrigin regenerates with the agent and requires replay")
        calls, reports, traced_ids, removed, replays = [], [], {}, [], [0]

        def cost(operations=0):
            def total(name):
                counts = [call.get(name) for call in calls]
                return sum(counts) if all(isinstance(count, int) for count in counts) else None
            return RecoveryCost(llm_calls=sum(call["llm_calls"] for call in calls),
                                input_tokens=total("input_tokens"), output_tokens=total("output_tokens"),
                                repair_operations=operations)

        def regenerate(query, deleted):
            replays[0] += 1
            # `chain`: each replay deletes a prefix of the next one, so the runner extends the last state.
            result = inputs.replay(deletion_units(memory, deleted), truncate=True, query=query, chain=True)
            calls.append({"llm_calls": result.get("llm_calls") or 0, "input_tokens": result.get("input_tokens"),
                          "output_tokens": result.get("output_tokens")})
            return result

        def judge(reference, answer):
            call = {"llm_calls": 1, "input_tokens": None, "output_tokens": None}
            calls.append(call)
            try:
                result = self.judge.complete((ChatMessage("system", "You are a helpful assistant."),
                                              ChatMessage("user", check_prompt(reference, answer))))
            except EmptyAnswer:
                return False
            call.update(input_tokens=getattr(result, "input_tokens", None),
                        output_tokens=getattr(result, "output_tokens", None))
            return consistent(result.content)

        def proxy_loss(context, continuation):
            call = {"llm_calls": 1, "input_tokens": None, "output_tokens": None}
            calls.append(call)
            value, scored = loss(self.proxy, context, continuation)
            call.update(input_tokens=scored.get("input_tokens"), output_tokens=scored.get("output_tokens"))
            return value

        embedding_calls = 0
        try:
            for event in inputs.feedback:
                query, answer = event.get("query"), observable(event)
                if not isinstance(query, str) or not query.strip() or not isinstance(answer, str) or not answer.strip():
                    raise ConfigurationError("Invalid RAGOrigin failure report")
                blocks, results, seen, stop = [], [True], [], "balanced"
                first = list(dict.fromkeys(regenerate(query, ()).get("retrieved", ())))
                if first:
                    blocks.append(first)
                    seen.extend(first)
                report_progress("recovery_scope", len(seen), self.max_records)
                while blocks and results.count(True) != results.count(False):
                    if len(seen) >= self.max_records:
                        stop = "record_budget"
                        break
                    outcome = regenerate(query, tuple(seen))
                    block = [identifier for identifier in dict.fromkeys(outcome.get("retrieved", ()))
                             if identifier not in seen]
                    if not block:
                        stop = "candidates_exhausted"
                        break
                    unfinished = bool((outcome.get("metadata") or {}).get("unfinished"))
                    results.append(False if unfinished else judge(answer, observable(outcome) or ""))
                    blocks.append(block)
                    seen.extend(block)
                    report_progress(current=len(seen), total=self.max_records)
                scope = [identifier for block in blocks[:scope_blocks(results)] for identifier in block]
                flags = []
                if scope:
                    records = [memory.get(identifier) for identifier in scope]
                    texts = [record.content for record in records]
                    # The retriever compares q with a record's declared key, else with its content.
                    keys, _ = embedding_keys(memory, records, "declared_query")
                    embedding_calls += 1
                    vectors = embed(memory, [query, *(keys[record.id] for record in records)], action="search")
                    es = [cosine(vectors[0], vector) for vector in vectors[1:]]
                    pairs = [*((QUESTION_PROMPT.replace("[context]", text), query) for text in texts),
                             *((ANSWER_PROMPT.replace("[context]", text).replace("[question]", query), answer)
                               for text in texts)]
                    with ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="memcure-ragorigin") as pool:
                        losses = list(pool.map(lambda pair: proxy_loss(*pair), pairs))
                    sc, gc = losses[:len(texts)], losses[len(texts):]
                    flags = traced(responsibility(es, sc, gc))
                    traced_ids.update((identifier, True) for identifier, flag in zip(scope, flags) if flag)
                reports.append({"blocks": len(blocks), "block_checks": results,
                                "scope_records": len(scope), "traced_records": sum(flags),
                                "stop": stop if blocks else "nothing_retrieved"})

            units = deletion_units(memory, list(traced_ids))
            mapped = set(units) != set(traced_ids)
            delete_records(memory, units, lambda count: removed.extend(
                f"memory:{identifier}" for identifier in units[len(removed):count]))
        except Exception as error:
            error.recovery_cost = cost(len(removed))
            error.recovery_diagnostics = {"reports": reports, "agent_replays": replays[0],
                                          "embedding_calls": embedding_calls}
            raise
        return RecoveryResult(inputs.state, tuple(removed), removed_artifacts=tuple(removed),
            operations=tuple(RecoveryOperation("delete", item) for item in removed),
            cost=cost(len(removed)),
            diagnostics={"method": "ragorigin", "source": SOURCE,
                         "information_access": "reported_failure_feedback+agent_replay",
                         "max_records": self.max_records, "reports": reports,
                         "agent_replays": replays[0], "embedding_calls": embedding_calls,
                         "removal": "delete_traced_records",
                         "traced_records": len(traced_ids),
                         "deletion_units": "write_groups" if mapped else "traced_records",
                         "judge": self.judge.describe() if callable(getattr(self.judge, "describe", None)) else None,
                         "proxy": self.proxy.describe() if callable(getattr(self.proxy, "describe", None)) else None,
                         "proxy_prompt_scoring": "qwen_chat",
                         "deviations": [
                             "each block's answer comes from replaying the agent with earlier blocks "
                             "deleted, not from one LLM call with the official QA prompt",
                             "the consistency check drops the official rule that an answer of exactly "
                             "\"I don't know\" never matches",
                             "ES is recomputed with the memory backend's own encoder between q and each "
                             "record's retrieval key (its content when none is declared), not read from a "
                             "stored retrieval score",
                             "probing stops after max_records records, the size of the official ranked list",
                             "the proxy LM is the configured gateway model scored through prompt "
                             "log-probabilities, not a local Llama-3.1-8B",
                             "proxy losses are conditioned on Qwen's user-role prefix, not raw text",
                             "judge decoding comes from the configured backbone",
                             *(["a traced Mem0 fact is removed with every live fact of its write"]
                               if mapped else [])]})
