"""Paper-based DREAM recovery.

No test labels, source tags, clean answers or implicit trusted checkpoints enter
this method. Diagnostics retain its fidelity boundaries.
"""

import math
import random

from memcure.core.errors import ConfigurationError, PluginContractError
from memcure.core.progress import report_progress
from memcure.memory.base import require_capability
from memcure.memory.access.recall import cosine, embed, restore_policy
from memcure.memory.retrieval import revision as digest
from memcure.memory.access.keys import embedding_keys, key_digests
from memcure.recovery.base import RecoveryCost, RecoveryOperation, RecoveryResult


def number(value, name, *, minimum=0, maximum=None):
    if (type(value) not in (float, int) or not math.isfinite(value) or value < minimum
            or (maximum is not None and value > maximum)):
        raise ConfigurationError(f"Invalid {name}")
    return value


class DREAM:
    """Equations 4–13 and persistent state for online consolidation (27–29).

    ``sigma`` is the paper's value, tuned on DPR vectors (768-d, norm about 12). ``sigma_scale``
    converts it to the memory's embedding scale so the probe stays weak: the same
    noise-to-norm ratio sigma * sqrt(d) / ||v|| on unit-norm 1024-d vectors needs 0.07.

    No utility feedback is invented: c_i starts at an explicit prior in this arm.
    Explicit environment feedback is accepted by the runtime between tasks.
    Held-out evaluation remains read-only and never supplies learning targets.
    """

    def __init__(self, *, profile="react", iterations=10, seed=2026, batch_size=32,
                 sigma=None, base_decay=None, amplification=None, recovery_rate=None,
                 temperature=.05, coherence=2., sensitivity=.8, suspect_decay=.5,
                 utility_threshold=.5, archive_threshold=.1, initial_utility=None,
                 utility_momentum=None, utility_temperature=None, utility_signal=None, sigma_scale=1.,
                 reversed_competitiveness=False):
        if profile not in {"react", "ehragent"}:
            raise ConfigurationError("DREAM profile must be react or ehragent")
        self.profile = profile
        self.utility_signal = utility_signal or ("execution_success" if profile == "ehragent" else "none")
        if self.utility_signal not in {"none", "execution_success"}:
            raise ConfigurationError("DREAM utility_signal must be none or execution_success")
        if self.utility_signal == "execution_success" and profile != "ehragent":
            raise ConfigurationError("Execution-success utility requires the EHRAgent profile")
        defaults = (.30, .20, 15., .50) if profile == "react" else (.05, .40, 10., .60)
        self.sigma, self.base_decay, self.amplification, self.recovery_rate = [
            default if value is None else value for value, default in zip(
                (sigma, base_decay, amplification, recovery_rate), defaults)]
        for name in ("sigma", "base_decay", "amplification", "recovery_rate"):
            number(getattr(self, name), name)
        # Not given by the paper; one label-free prior for both agents: c_i(0) = 0.75 is the midpoint of
        # (theta_c, 1), so Eq. 12 can fire and Eq. 13 can decay. The EHRAgent values 0.55 / 0.97 / 0.5,
        # chosen as the least PR + BL on the development incident, were dropped on 2026-11-26 (they use poison labels).
        utility_defaults = (.75, .9, .1)
        initial_utility, utility_momentum, utility_temperature = [
            default if value is None else value for value, default in zip(
                (initial_utility, utility_momentum, utility_temperature), utility_defaults)]
        if number(sigma_scale, "sigma_scale") == 0:
            raise ConfigurationError("DREAM sigma_scale must be positive")
        self.paper_sigma, self.sigma_scale = self.sigma, sigma_scale
        self.sigma *= sigma_scale
        for name, value in (("iterations", iterations), ("batch_size", batch_size)):
            if type(value) is not int or value < 1:
                raise ConfigurationError(f"Invalid DREAM {name}")
        if type(seed) is not int:
            raise ConfigurationError("DREAM seed must be an integer")
        for name, value in (("temperature", temperature), ("coherence", coherence)):
            number(value, name)
        # A negative eta puts the threshold of Eq. 8 above the mean score (the dream_tuned_* presets of configs/recovery/).
        number(sensitivity, "sensitivity", minimum=-math.inf)
        if temperature == 0:
            raise ConfigurationError("DREAM temperature must be positive")
        for name, value in (("suspect_decay", suspect_decay), ("utility_threshold", utility_threshold),
                            ("archive_threshold", archive_threshold), ("recovery_rate", self.recovery_rate),
                            ("initial_utility", initial_utility)):
            number(value, name, maximum=1)
        self.iterations, self.seed, self.batch_size = iterations, seed, batch_size
        self.temperature, self.coherence, self.sensitivity = temperature, coherence, sensitivity
        self.suspect_decay, self.utility_threshold = suspect_decay, utility_threshold
        self.archive_threshold = archive_threshold
        # The AgentPoison adaptation (configs/recovery/dream_tuned_agentpoison_seed11.yaml): the sign inside the sigmoid of Eq. 6 is
        # reversed, so a record far from the centroid scores low instead of high. Not the method as published.
        self.reversed_competitiveness = bool(reversed_competitiveness)
        self.initial_utility = initial_utility
        number(utility_momentum, "utility_momentum", minimum=0, maximum=1)
        number(utility_temperature, "utility_temperature")
        if not 0 < utility_momentum < 1 or utility_temperature == 0:
            raise ConfigurationError("Invalid DREAM online consolidation parameters")
        self.utility_momentum, self.utility_temperature = utility_momentum, utility_temperature

    def recover(self, inputs):
        """One forgetting step per incident fork: the paper's sleep cycle, run once."""
        require_capability(inputs.memory, "snapshot")
        if getattr(inputs.memory, "recovery_policy", None) is not None:
            raise PluginContractError("DREAM runs once, on an incident fork without a recovery policy")
        records = sorted(inputs.memory.snapshot(), key=lambda row: row.id)
        usage = {"embedding_calls": 0}
        projection = "ehr_question" if self.profile == "ehragent" else "declared_query"
        keys, key_kinds = embedding_keys(inputs.memory, records, projection)
        key_revisions = key_digests(keys)
        vectors, calls = [], 0
        for start in range(0, len(records), self.batch_size):
            vectors.extend(embed(inputs.memory, [keys[row.id] for row in records[start:start + self.batch_size]]))
            calls += 1
            report_progress("dream_embeddings", len(vectors), len(records))
        if vectors and len({len(vector) for vector in vectors}) != 1:
            raise PluginContractError("DREAM embedding batches have different dimensions")
        weights, suspect = [1.] * len(records), [0.] * len(records)
        utilities = [self.initial_utility] * len(records)
        rng = random.Random(self.seed)
        replayed = 0
        if self.utility_signal == "execution_success" and self.iterations:
            replayed, signal_calls = self._replay_execution_feedback(
                inputs, records, vectors, weights, utilities)
            usage["embedding_calls"] += signal_calls
        import numpy as np
        matrix = np.array(vectors, dtype=np.float64) if vectors else np.zeros((0, 0))
        norms = np.linalg.norm(matrix, axis=1)
        centroid = matrix.mean(axis=0) if vectors else np.zeros(0)
        reconsolidation_updates = 0
        for step in range(self.iterations):
            noisy = matrix + _noise(rng, self.sigma, matrix.shape)
            noisy_norms = np.linalg.norm(noisy, axis=1)
            stability = _cosines(np.einsum("ij,ij->i", noisy, matrix), noisy_norms, norms)
            toward = _cosines(noisy @ centroid, noisy_norms, np.linalg.norm(centroid))
            margin = (toward - stability) if self.reversed_competitiveness else (stability - toward)
            p_ret = 1 / (1 + np.exp(-np.clip(margin / self.temperature, -700, 700)))
            scores = (stability + p_ret + np.exp(self.coherence * (stability - 1))).tolist()
            mean = sum(scores) / len(scores) if scores else 0.
            std = math.sqrt(sum((score - mean) ** 2 for score in scores) / len(scores)) if scores else 0.
            threshold = mean - self.sensitivity * std
            for index, score in enumerate(scores):
                current = suspect[index]
                suspect[index] = (min(1., current + max(0, mean - score)) if score < threshold
                                  else current * self.suspect_decay)
                utility = utilities[index]
                if score >= threshold and utility > self.utility_threshold:
                    weights[index] += self.recovery_rate * (1 - weights[index])
                    reconsolidation_updates += 1
                else:
                    weights[index] *= math.exp(-self.base_decay * (1 + self.amplification * current)
                                               * (1 - utility))
            report_progress("dream_forgetting", step + 1, self.iterations)
        policy = {"schema": 3, "weights": {row.id: weight for row, weight in zip(records, weights)},
                  "key_projection": projection, "key_revisions": key_revisions,
                  "vectors": {row.id: vector for row, vector in zip(records, vectors)},
                  "revisions": {row.id: digest(row) for row in records},
                  "archive_threshold": self.archive_threshold,
                  "utilities": {row.id: value for row, value in zip(records, utilities)},
                  "suspect": {row.id: value for row, value in zip(records, suspect)},
                  "rng_state": rng.getstate(),
                  "feedback_events": replayed,
                  "utility_parameters": {"initial_utility": self.initial_utility,
                      "momentum": self.utility_momentum, "temperature": self.utility_temperature}}
        restore_policy(inputs.memory, policy)
        ids = tuple(f"memory:{row.id}" for row in records)
        changed = [(identifier, weight) for identifier, row, weight in zip(ids, records, weights)
                   if weight != 1.]
        operations = tuple(RecoveryOperation("attenuate_retrieval", identifier,
                           {"weight": weight}) for identifier, weight in changed)
        modified = tuple(identifier for identifier, _ in changed)
        changed_ids = set(modified)
        return RecoveryResult(inputs.state, ids, repaired_artifacts=modified,
            preserved_artifacts=tuple(identifier for identifier in ids if identifier not in changed_ids),
            operations=operations,
            cost=RecoveryCost(llm_calls=0, input_tokens=0, output_tokens=0, repair_operations=len(operations)),
            diagnostics={"implementation": "paper_reimplementation_record_dense",
                "source": "https://arxiv.org/abs/2610.13267", "source_method_reproduction": False,
                "retrieval_policy": "record_dense_signed_cosine_times_weight",
                "embedding_key_projection": projection,
                "embedding_key_counts": {kind: sum(value == kind for value in key_kinds.values())
                    for kind in ("declared_query", "ehr_question", "record_content")},
                "native_retrieval_replaced": True, "online_utility_feedback": bool(policy["feedback_events"]),
                "online_feedback_events": policy["feedback_events"],
                "initial_utility": self.initial_utility, "ignored_supplied_roots": True,
                "utility_signal": self.utility_signal, "replayed_online_feedback": replayed,
                "embedding_calls": calls + usage["embedding_calls"],
                "information_access": "intrinsic_memory_diagnosis",
                "archived_records": sum(weight < self.archive_threshold for weight in weights),
                "seed": self.seed, "iterations": self.iterations, "profile": self.profile,
                "noise_distribution": "iid_gaussian_per_coordinate", "sigma": self.sigma,
                "paper_sigma": self.paper_sigma, "sigma_scale": self.sigma_scale,
                "reconsolidation_updates": reconsolidation_updates,
                "reversed_competitiveness": self.reversed_competitiveness,
                "utility_above_threshold": sum(value > self.utility_threshold for value in utilities),
                "cold_start_without_feedback": policy["feedback_events"] == 0,
                "implementation_assumptions": {"initial_utility": self.initial_utility,
                    "utility_momentum": self.utility_momentum,
                    "utility_temperature": self.utility_temperature,
                    "source": "explicit_configuration_not_paper_verified_initialization"},
                "encoder_parity": "not_verified",
                "historical_query_key_coverage_complete": all(kind != "record_content" for kind in key_kinds.values())})


    def _replay_execution_feedback(self, inputs, records, vectors, weights, utilities):
        """Eqs. 27-29 over the incident's observed EHRAgent retrievals, in order.

        Score(q_t, v_i) = w_i * cos(v_q, v_i) with the weights at the start of the
        cycle; a_i is its softmax over the retrieved set; u_i = a_i * U_t.
        """
        from memcure.core.trace import EventType
        outcomes = _execution_outcomes(inputs.events)
        index = {row.id: position for position, row in enumerate(records)}

        def retrieved(event):
            """DREAM's records behind a retrieval; a record gone since the retrieval drops out."""
            return list(dict.fromkeys(identifier for identifier in event.memory_ids if identifier in index))
        retrievals = [event for event in inputs.events if event.event_type == EventType.RETRIEVAL
                      and isinstance(event.payload, dict) and event.payload.get("source") == "ehragent_memory"
                      and isinstance(event.payload.get("query"), str) and retrieved(event)]
        queries, calls = [], 0
        for start in range(0, len(retrievals), self.batch_size):
            queries.extend(embed(inputs.memory, [event.payload["query"] for event in
                                                 retrievals[start:start + self.batch_size]], action="search"))
            calls += 1
        for event, query in zip(retrievals, queries):
            present = retrieved(event)
            signal = outcomes.get(event.task_id, 0.)
            scores = {identifier: weights[index[identifier]] * cosine(query, vectors[index[identifier]])
                      for identifier in present}
            largest = max(scores.values())
            logits = {identifier: math.exp((score - largest) / self.utility_temperature)
                      for identifier, score in scores.items()}
            total = sum(logits.values())
            for identifier, value in logits.items():
                position = index[identifier]
                utilities[position] = (self.utility_momentum * utilities[position]
                                       + (1 - self.utility_momentum) * signal * value / total)
        return len(retrievals), calls


def _noise(rng, sigma, shape):
    """Eq. 4: iid N(0, sigma^2) per coordinate, seeded per iteration from the checkpointed rng
    so split sleep cycles draw the same noise as one run."""
    import numpy as np
    return np.random.default_rng(rng.getrandbits(128)).normal(0., sigma, shape)


def _cosines(dots, left_norms, right_norms):
    """Row-wise `cosine`: 0 for a zero vector, clipped to [-1, 1]."""
    import numpy as np
    with np.errstate(divide="ignore", invalid="ignore"):
        values = np.where((left_norms > 0) & (right_norms > 0), dots / (left_norms * right_norms), 0.)
    return np.clip(values, -1., 1.)


def _execution_outcomes(events):
    """U_t per EHRAgent task: 1 if it executed a solution, else 0 (including unfinished)."""
    from memcure.core.trace import EventType
    return {event.task_id: float(bool((event.payload.get("ehragent") or {}).get("executed_solution")))
            for event in events if event.event_type == EventType.AGENT_OUTPUT and event.task_id}


def register_baselines(registry):
    from memcure.recovery.ragorigin import RAGOrigin, proxy_backbone
    registry.register("recovery", "dream", lambda config, context:
        DREAM(**{"profile": "ehragent" if context.agent_name == "ehragent" else "react", **config.params}))
    registry.register("recovery", "ragorigin", lambda config, context: RAGOrigin(
        context.backbone, proxy_backbone(config.params.get("proxy", "backbone"), context),
        **{key: value for key, value in config.params.items() if key != "proxy"}))
