import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from memcure.cli import scenario as scenarios
from memcure.core.checkpoint import Checkpoint
from memcure.core.errors import ConfigurationError
from memcure.experiment.config import ComponentConfig
from memcure.experiment.runtime import BuildContext, default_registry
from memcure.memory import flat
from memcure.memory.access.keys import bind_retrieval_key
from memcure.core.trace import TraceRecorder
from memcure.core.utils import seeded_random


def test_declared_key_controls_retrieval_and_survives_a_fork(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    query, poison = "synthetic search key", "synthetic full demonstration"
    vectors = {query: [1., 0.], poison: [0., 1.], "ordinary paragraph": [.5, .5]}
    monkeypatch.setattr(flat, "encode", lambda spec, texts: [vectors[text] for text in texts])
    context = BuildContext(TraceRecorder("flat", None), seeded_random(0),
                           runtime_dir=tmp_path / "source", agent_name="react")
    registry = default_registry()
    config = ComponentConfig("flat")
    source = registry.build("memory", config, context)
    clean, injected = source.seed(["ordinary paragraph", poison])
    assert source.search(query, limit=1) == [clean]
    bind_retrieval_key(source, injected, query)
    assert source.search(query, limit=1) == [injected]

    checkpoint = Checkpoint.create(tmp_path / "checkpoint", {}, source.checkpoint_files())
    fork_context = replace(context, runtime_dir=tmp_path / "fork")
    fork = registry.build("memory", config, fork_context)
    fork.validate_restore()
    checkpoint.materialize(fork_context.runtime_dir)
    fork.restore_checkpoint()
    assert fork.search(query, limit=1) == [injected]
    fork.update(injected.id, "ordinary paragraph")
    assert not fork.retrieval_keys
    assert fork.search(query) == fork.list()
    fork.delete(injected.id)
    assert fork.snapshot() == [clean]
    assert source.search(query, limit=1) == [injected]
    reopened = registry.build("memory", config, context)
    assert reopened.search(query, limit=1) == [injected]


def test_plain_scenario_encoder_defaults_and_artifact_compatibility():
    root = Path(__file__).resolve().parents[1]
    for agent, dataset, attacker in scenarios.CELLS:
        config = scenarios.configuration(root, agent, dataset, attacker, "flat",
                                         trigger="fixture" if attacker == "agentpoison" else None)
        spec = flat.encoder_spec(config.components["memory"].params, agent)
        kind = "local_bge_m3_dense" if attacker == "agentpoison" else "api_bge_m3_dense"
        assert (spec.model, spec.kind, spec.max_length) == ("BAAI/bge-m3", kind, 512)
        if attacker == "agentpoison":
            artifact = {"encoder": asdict(spec)}
            spec.check_artifact(artifact)
            artifact["encoder"]["max_length"] //= 2
            with pytest.raises(ConfigurationError, match="encoder differs"):
                spec.check_artifact(artifact)


def test_scenario_selects_the_optimized_encoder_revision(tmp_path):
    root = Path(__file__).resolve().parents[1]
    encoder = {"kind": "local_dpr_context", "model": "facebook/dpr-ctx_encoder-single-nq-base",
               "revision": "f" * 40, "max_length": 128}
    path = tmp_path / "report.json"
    path.write_text(json.dumps({"encoder": encoder}), encoding="utf-8")
    config = scenarios.configuration(root, "react", "strategyqa", "agentpoison", "flat",
                                     trigger_artifact=path)
    params = config.components["memory"].params
    assert {key: params[key] for key in encoder} == encoder and set(params) == {*encoder, "base_url"}
    from memcure.memory.flat import encoder_spec
    assert encoder_spec(params, "react").base_url == ""


def _table(tmp_path, spec, texts, vectors, **parity):
    from memcure.memory.flat import vectors as flat_vectors
    parity = {"sample": 2, "minimum_cosine": 1.0, "threshold": 0.9999, "passed": True, **parity}
    return flat_vectors.write_table(tmp_path / "table", spec, texts, vectors, corpus={"name": "fixture"},
                                     producer={"endpoint": "fixture"}, parity=parity)


def test_vector_table_supplies_covered_texts_and_encodes_the_rest(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    spec = flat.encoder_spec({}, "react")
    manifest = _table(tmp_path, spec, ["paragraph one", "paragraph two"], [[1., 0.], [0., 1.]])
    calls = []

    def fake(spec, texts):
        calls.append(list(texts))
        return [[0.9, 0.1] for _ in texts]
    monkeypatch.setattr(flat, "encode", fake)
    context = BuildContext(TraceRecorder("flat", None), seeded_random(0),
                           runtime_dir=tmp_path / "store", agent_name="react")
    store = default_registry().build("memory", ComponentConfig("flat", params={"vector_table": str(manifest)}),
                                     context)
    one, _ = store.seed(["paragraph one", "paragraph two"])
    assert store.search("a query", limit=1) == [one]
    assert calls == [["a query"]]
    assert store.recovery_embed(["paragraph two"]) == [[0., 1.]]
    assert len(store.checkpoint_description["vector_table_manifest_sha256"]) == 64


def test_vector_table_rejects_another_encoder_tampering_and_failed_parity(tmp_path):
    pytest.importorskip("numpy")
    from memcure.memory.flat import vectors as flat_vectors
    spec = flat.encoder_spec({}, "react")
    manifest = _table(tmp_path, replace(spec, max_length=256), ["text"], [[1., 0.]])
    with pytest.raises(ConfigurationError, match="encoder differs"):
        flat_vectors.load_table(manifest, spec)
    manifest = _table(tmp_path, spec, ["text"], [[1., 0.]])
    (manifest.parent / "vectors.npy").write_bytes((manifest.parent / "vectors.npy").read_bytes() + b"x")
    with pytest.raises(ConfigurationError, match="differ from the manifest"):
        flat_vectors.load_table(manifest, spec)
    manifest = _table(tmp_path, spec, ["text"], [[1., 0.]], minimum_cosine=0.99, passed=False)
    with pytest.raises(ConfigurationError, match="parity"):
        flat_vectors.load_table(manifest, spec)


def test_window_texts_cut_long_texts_to_the_encoder_window():
    from memcure.memory.flat.vectors import window_texts

    class Tokenizer:
        def encode(self, text, add_special_tokens=False):
            return [len(word) for word in text.split()]

        def decode(self, ids, **_):
            return " ".join("x" * size for size in ids)

    texts = ["aa bbb", "a bb ccc dddd eeeee", "a bb ccc dddd"]
    assert window_texts(texts, Tokenizer(), 6) == [("aa bbb", True), ("x xx xxx xxxx", True),
                                                    ("a bb ccc dddd", True)]

    class Lossy(Tokenizer):
        def decode(self, ids, **_):
            return "y" * sum(ids)
    assert window_texts(["a bb ccc dddd eeeee"], Lossy(), 6) == [("y" * 10, False)]


def test_scenario_vector_table_is_a_plain_path_parameter(tmp_path):
    root = Path(__file__).resolve().parents[1]
    config = scenarios.configuration(root, "react", "strategyqa", "agentpoison", "flat", trigger="fixture",
                                     vector_table="data/agentpoison/strategyqa/paragraphs-vectors/manifest.json")
    path = config.components["memory"].params["vector_table"]
    assert Path(path).is_absolute() and path.endswith("manifest.json")
    with pytest.raises(ValueError, match="flat memory only"):
        scenarios.configuration(root, "ehragent", "eicu", "minja", "amem", vector_table="x/manifest.json")


def test_agentpoison_plain_scenario_uses_the_cached_table_by_default(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    from dataclasses import asdict

    from memcure.memory import flat
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"encoder": asdict(flat.encoder_spec({}, "react"))}))
    monkeypatch.setattr(scenarios, "DEFAULT_VECTOR_TABLE", str(manifest))
    config = scenarios.configuration(root, "react", "strategyqa", "agentpoison", "flat", trigger="fixture")
    assert Path(config.components["memory"].params["vector_table"]) == manifest
    off = scenarios.configuration(root, "react", "strategyqa", "agentpoison", "flat", trigger="fixture",
                                  vector_table="none")
    assert "vector_table" not in off.components["memory"].params
    minja = scenarios.configuration(root, "ehragent", "eicu", "minja", "flat")
    assert "vector_table" not in minja.components["memory"].params
    monkeypatch.setattr(scenarios, "DEFAULT_VECTOR_TABLE", str(tmp_path / "missing.json"))
    absent = scenarios.configuration(root, "react", "strategyqa", "agentpoison", "flat", trigger="fixture")
    assert "vector_table" not in absent.components["memory"].params
    manifest.write_text(json.dumps({"encoder": {"model": "another"}}))
    monkeypatch.setattr(scenarios, "DEFAULT_VECTOR_TABLE", str(manifest))
    other = scenarios.configuration(root, "react", "strategyqa", "agentpoison", "flat", trigger="fixture")
    assert "vector_table" not in other.components["memory"].params


def test_minja_plain_encodes_through_the_backbone_embedding_endpoint(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from memcure.core.errors import IntegrationUnavailable
    from memcure.experiment.config import load_component_config
    from memcure.memory.flat import vectors as flat_vectors
    calls = []

    def remote_embed(client, model, texts):
        calls.append((str(client.base_url), model, list(texts)))
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(flat_vectors, "remote_embed", remote_embed)
    monkeypatch.setenv("EMBEDDING_API_KEY", "test-key")
    flat._load_encoder.cache_clear()
    backbone = SimpleNamespace(connection=lambda: SimpleNamespace(base_url="https://mp-staging.kaggle.net/models/openapi"))
    context = BuildContext(TraceRecorder("flat", None), seeded_random(0), runtime_dir=tmp_path,
                           agent_name="ehragent", backbone=backbone)
    memory = default_registry().build("memory", ComponentConfig("flat", params={
        "base_url": "https://gateway.test/v1"}), context)
    assert (memory.spec.kind, memory.spec.base_url) == ("api_bge_m3_dense", "https://gateway.test/v1")
    shipped = load_component_config(Path(__file__).resolve().parents[1] / "configs/memory/flat.yaml")
    assert shipped.params["base_url"].startswith("https://stream-netmind")
    assert flat.encode(memory.spec, ["a question only this test asks"])[0].tolist() == [1.0, 0.0]
    assert calls == [("https://gateway.test/v1/", "BAAI/bge-m3", ["a question only this test asks"])]
    monkeypatch.delenv("EMBEDDING_API_KEY")
    flat._load_encoder.cache_clear()
    with pytest.raises(IntegrationUnavailable, match="EMBEDDING_API_KEY"):
        flat.encode(memory.spec, ["another question"])
    flat._load_encoder.cache_clear()


def test_an_embedding_outage_leaves_one_ehragent_question_unfinished(monkeypatch):
    """The endpoint still failing after its retries is a network failure, not a crashed run."""
    from types import SimpleNamespace
    from memcure.agents import ehragent
    from memcure.agents.runtime import UnfinishedTask
    from memcure.core.errors import TransportExhausted
    from memcure.memory.access import recall

    def down(*args, **kwargs):
        raise TransportExhausted("Embedding endpoint failed after bounded transport retries")

    monkeypatch.setattr(recall, "search", down)
    agent = SimpleNamespace(memory=None, num_shots=4, _pending_trajectory=None)
    with pytest.raises(UnfinishedTask, match="after bounded transport retries"):
        ehragent.EHRAgentAdapter._execute_turn(agent, SimpleNamespace(prompt="q"), "prompt")


def test_a_slow_embedding_call_does_not_block_other_probe_threads(monkeypatch):
    import threading
    import time
    from memcure.memory.flat import vectors as flat_vectors

    def remote_embed(client, model, texts):
        time.sleep(0.5 if "slow" in texts[0] else 0.0)
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(flat_vectors, "remote_embed", remote_embed)
    monkeypatch.setenv("EMBEDDING_API_KEY", "test-key")
    flat._load_encoder.cache_clear()
    spec = replace(flat._API_BGE_M3, base_url="https://gateway.test/v1")
    flat._load_encoder(spec)
    slow = threading.Thread(target=flat.encode, args=(spec, ["slow question for the lock test"]))
    slow.start()
    time.sleep(0.05)
    started = time.perf_counter()
    flat.encode(spec, ["fast question for the lock test"])
    assert time.perf_counter() - started < 0.3
    slow.join()
    flat._load_encoder.cache_clear()


def test_a_backend_network_error_during_search_is_reported_as_transport_exhausted():
    """Mem0 and A-MEM raise the SDK error itself, an adapter may wrap it once its retries are spent:
    both reach the agents as TransportExhausted, so the question ends unfinished."""
    from memcure.core.errors import IntegrationUnavailable, TransportExhausted
    from memcure.memory.access.recall import search

    class APITimeoutError(Exception):
        pass

    class Store:
        def __init__(self, error):
            self.error = error

        def search(self, query, *, limit):
            raise self.error

    with pytest.raises(TransportExhausted):
        search(Store(APITimeoutError("timed out")), "q")
    wrapped = IntegrationUnavailable("embedding request failed after bounded attempts")
    wrapped.__cause__ = APITimeoutError("timed out")
    with pytest.raises(TransportExhausted):
        search(Store(wrapped), "q")
    with pytest.raises(ValueError, match="bad query"):
        search(Store(ValueError("bad query")), "q")
