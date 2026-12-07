"""Precomputed flat-store vectors for the StrategyQA knowledge base, built with the hosted BGE-M3 endpoint.

The flat store encodes with local BGE-M3 (CLS, normalized, 512 tokens), the window the
AgentPoison ReAct code also truncates to. The hosted endpoint serves the same weights but
embeds the whole text, so each text longer than the window is first cut to it with the
same tokenizer; a cut whose decoded text does not re-tokenize to the same IDs is encoded
locally instead. A random sample, cut texts included, is re-encoded locally, and the table
is written only if every sample reaches the cosine threshold.

    uv run --locked --extra flat-memory python -m memcure.memory.flat.vectors \
        --env-file .env --output data/agentpoison/strategyqa/paragraphs-vectors

Run a scenario with ``--vector-table data/agentpoison/strategyqa/paragraphs-vectors/manifest.json``.
"""

import argparse
import json
import os
import random
import time
from dataclasses import asdict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

from memcure.benchmarks.sources import file_hash
from memcure.core.errors import ConfigurationError, IntegrationUnavailable, TransportExhausted

KIND = "flat_vector_table_v1"
_ENCODER_KEYS = ("model", "revision", "max_length", "kind")


def text_digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def window_texts(texts, tokenizer, max_length):
    """Each text as the endpoint must receive it to match the local window.

    Returns (text, exact) pairs: a text within the window is sent unchanged; a longer one is
    cut to ``max_length - 2`` content tokens (the encoder adds two special tokens). ``exact``
    is False when the cut does not re-tokenize to the same IDs, so it must be encoded locally.
    """
    limit = max_length - 2
    result = []
    for text in texts:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) <= limit:
            result.append((text, True))
            continue
        cut = tokenizer.decode(ids[:limit], skip_special_tokens=True, clean_up_tokenization_spaces=True)
        result.append((cut, tokenizer.encode(cut, add_special_tokens=False) == ids[:limit]))
    return result


def remote_embed(client, model, texts, *, batch=32, retries=8):
    from memcure.core.llm import gives_up, retry_delay, sdk_retry_after, transient_sdk_error
    from memcure.memory.retrieval import validate_vectors

    vectors = []
    for start in range(0, len(texts), batch):
        chunk = list(texts[start:start + batch])
        for attempt in range(retries + 1):
            try:
                response = client.embeddings.create(model=model, input=chunk)
                break
            except Exception as error:
                from openai import APIConnectionError
                if not (isinstance(error, APIConnectionError) or transient_sdk_error(error)):
                    raise IntegrationUnavailable("Embedding endpoint rejected the request") from error
                if gives_up(attempt, retries, getattr(error, "status_code", None)):
                    raise TransportExhausted("Embedding endpoint failed after bounded transport retries") from error
                time.sleep(retry_delay(attempt, status=getattr(error, "status_code", None),
                                       retry_after=sdk_retry_after(error)))
        rows = [row.embedding for row in sorted(response.data, key=lambda row: row.index)]
        validate_vectors(rows, len(chunk))
        vectors.extend(rows)
    return vectors


def write_table(directory, spec, texts, vectors, *, corpus, producer, parity):
    """Write vectors.npy and manifest.json; returns the manifest path."""
    import numpy as np

    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] != len(texts):
        raise ConfigurationError("Vector table rows must match the corpus texts")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / "vectors.npy", matrix, allow_pickle=False)
    manifest = {"kind": KIND, "encoder": {key: asdict(spec)[key] for key in _ENCODER_KEYS},
                "corpus": corpus, "producer": producer, "parity": parity,
                "text_sha256": [text_digest(text) for text in texts],
                "vectors": {"file": "vectors.npy", "sha256": file_hash(directory / "vectors.npy"),
                            "dtype": "float32", "shape": list(matrix.shape)}}
    path = directory / "manifest.json"
    path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return path


@lru_cache(maxsize=4)
def _read_table(path, digest):
    import numpy as np

    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    if manifest.get("kind") != KIND:
        raise ConfigurationError("Not a flat vector table manifest")
    parity = manifest.get("parity") or {}
    if not parity.get("passed") or parity.get("minimum_cosine", 0) < parity.get("threshold", 1):
        raise ConfigurationError("Flat vector table did not pass its local parity check")
    vectors_path = Path(path).parent / manifest["vectors"]["file"]
    if file_hash(vectors_path) != manifest["vectors"]["sha256"]:
        raise ConfigurationError("Flat vector table vectors differ from the manifest")
    matrix = np.load(vectors_path, allow_pickle=False)
    digests = manifest["text_sha256"]
    if list(matrix.shape) != manifest["vectors"]["shape"] or matrix.shape[0] != len(digests):
        raise ConfigurationError("Flat vector table shape differs from the manifest")
    table = {}
    for digest, row in zip(digests, matrix, strict=True):
        table.setdefault(digest, row)
    return manifest["encoder"], table


def load_table(path, spec):
    """Validated (manifest digest, text sha256 -> vector) for an encoder spec."""
    path = Path(path).resolve()
    if not path.is_file():
        raise ConfigurationError("Flat vector table manifest not found")
    digest = file_hash(path)
    encoder, table = _read_table(str(path), digest)
    if any(encoder.get(key) != getattr(spec, key) for key in _ENCODER_KEYS):
        raise ConfigurationError("Flat vector table encoder differs from the flat memory encoder")
    return digest, table


def build(output, *, data_root="data", memory_config="configs/memory/mem0.yaml",
          sample=64, threshold=0.9999, seed=2026):
    import numpy as np
    from openai import OpenAI
    from transformers import AutoTokenizer

    from memcure.benchmarks.scenario_data import ScenarioData
    from memcure.experiment.config import load_component_config
    from memcure.memory.flat import _load_encoder, encoder_spec

    spec = encoder_spec({}, "react")
    params = load_component_config(memory_config).params
    if params.get("embedding_model") != spec.model:
        raise ConfigurationError("The endpoint model differs from the flat memory encoder")
    if not os.environ.get("EMBEDDING_API_KEY") or not params.get("embedding_base_url"):
        raise ConfigurationError("Building the vector table requires embedding_base_url and EMBEDDING_API_KEY")
    data = ScenarioData("strategyqa", "agentpoison", root=Path(data_root))
    texts = list(data.background)
    paragraphs = Path(data_root) / "agentpoison/strategyqa/processed/paragraphs.json"
    tokenizer = AutoTokenizer.from_pretrained(spec.model, revision=spec.revision, local_files_only=True)
    windowed = window_texts(texts, tokenizer, spec.max_length)
    from memcure.core.llm import retried_embeddings
    client = retried_embeddings(OpenAI(api_key=os.environ["EMBEDDING_API_KEY"],
                                       base_url=params["embedding_base_url"], timeout=120), 0)
    remote_rows = [index for index, (_, exact) in enumerate(windowed) if exact]
    local_rows = [index for index, (_, exact) in enumerate(windowed) if not exact]
    vectors = [None] * len(texts)
    for index, vector in zip(remote_rows, remote_embed(client, params["embedding_model"],
                                                       [windowed[i][0] for i in remote_rows]), strict=True):
        vectors[index] = vector
    encoder = _load_encoder(spec)
    if local_rows:
        for index, vector in zip(local_rows, encoder([texts[i] for i in local_rows]), strict=True):
            vectors[index] = vector
    cut = [index for index, (text, exact) in enumerate(windowed) if exact and text != texts[index]]
    rng = random.Random(seed)
    picked = rng.sample(cut, min(len(cut), sample // 4))
    rest = [index for index in remote_rows if index not in set(picked)]
    picked += rng.sample(rest, min(len(rest), sample - len(picked)))
    local = np.asarray(encoder([texts[i] for i in picked]), dtype=np.float64)
    remote = np.asarray([vectors[i] for i in picked], dtype=np.float64)
    local /= np.linalg.norm(local, axis=1, keepdims=True)
    remote /= np.linalg.norm(remote, axis=1, keepdims=True)
    cosines = (local * remote).sum(axis=1)
    parity = {"sample": len(picked), "cut_texts_in_sample": min(len(cut), sample // 4),
              "minimum_cosine": float(cosines.min()), "mean_cosine": float(cosines.mean()),
              "threshold": threshold, "passed": bool(cosines.min() >= threshold), "seed": seed}
    if not parity["passed"]:
        raise ConfigurationError(f"Endpoint vectors differ from the local encoder: {parity}")
    corpus = {"name": "strategyqa_train_paragraphs", "file_sha256": file_hash(paragraphs),
              "count": len(texts), "unique_texts": len(set(texts))}
    producer = {"endpoint": params["embedding_base_url"], "model": params["embedding_model"],
                "remote_rows": len(remote_rows), "local_rows": len(local_rows),
                "cut_to_window": len(cut) + len(local_rows)}
    return write_table(output, spec, texts, vectors, corpus=corpus, producer=producer, parity=parity), parity


def main():
    from memcure.core.utils import load_env_file

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=Path("data/agentpoison/strategyqa/paragraphs-vectors"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--memory-config", type=Path, default=Path("configs/memory/mem0.yaml"))
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--sample", type=int, default=64)
    parser.add_argument("--threshold", type=float, default=0.9999)
    args = parser.parse_args()
    if args.env_file:
        load_env_file(args.env_file)
    path, parity = build(args.output, data_root=args.data_root, memory_config=args.memory_config,
                         sample=args.sample, threshold=args.threshold)
    print(json.dumps({"manifest": str(path), "parity": parity}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
