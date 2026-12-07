
import pytest

from memcure.memory.retrieval import DenseRetriever, EmbeddingError, validate_vectors
from memcure.core.schemas import MemoryRecord


def record(name, content):
    return MemoryRecord(name, content, '2026-09-17', '2026-09-17')


class Embedder:
    def __init__(self):
        self.calls = 0
        self.values = {'east': [3., 0.], 'north': [0., 5.], 'query': [1., 0.]}
    def describe(self):
        return {'model': 'offline-test'}
    def embed(self, texts):
        self.calls += 1
        return [self.values[t] for t in texts]


def test_cosine_ties_and_snapshot():
    embedder = Embedder()
    r = DenseRetriever(embedder, batch_size=2)
    r.index([record('z', 'east'), record('a', 'east'), record('b', 'north')])
    hits = r.search('query', limit=2)
    assert [h.record.id for h in hits] == ['a', 'z']
    assert [h.score for h in hits] == [1., 1.]
    restored = DenseRetriever(embedder)
    before = embedder.calls
    restored.restore_state(r.export_state())
    assert embedder.calls == before
    assert restored.search('query') == r.search('query')
    restored.index([record('b', 'north')])
    assert r.search('query')[0].record.id == 'a'
    hits[0].record.metadata['changed'] = True
    assert not r.search('query')[0].record.metadata


def test_reindex_is_atomic_and_explicit():
    e = Embedder()
    r = DenseRetriever(e, batch_size=1)
    r.index([record('a', 'east')])
    old = r.search('query')[0]
    e.values['bad'] = [0., 0.]
    with pytest.raises(EmbeddingError):
        r.index([record('a', 'north'), record('b', 'bad')])
    assert r.search('query')[0] == old
    r.index([record('a', 'north')])
    assert r.search('query')[0].revision != old.revision
    with pytest.raises(ValueError, match='Duplicate'):
        r.index([record('a', 'east'), record('a', 'north')])
    e.values['query'] = [1., 0., 0.]
    with pytest.raises(EmbeddingError, match='dimensions'):
        r.search('query')
    r.index([])
    before = e.calls
    assert r.search('query') == [] and e.calls == before


@pytest.mark.parametrize('vectors', [[[0, 0]], [[float('nan'), 1]], [[True, 1]], [[]]])
def test_invalid_vectors(vectors):
    with pytest.raises(EmbeddingError):
        validate_vectors(vectors, 1)



def test_dream_shortlist_builds_its_matrix_once_per_policy_and_matches_the_exact_scan():
    pytest.importorskip("numpy")
    import random
    from types import SimpleNamespace

    from memcure.memory.access.recall import top_scores
    rng = random.Random(0)
    rows = [SimpleNamespace(id=f"r{index}") for index in range(50)]
    policy = {"weights": {row.id: rng.random() for row in rows},
              "vectors": {row.id: [rng.gauss(0, 1) for _ in range(8)] for row in rows}}
    query, memory = [rng.gauss(0, 1) for _ in range(8)], SimpleNamespace()
    exact = lambda subset: top_scores(query, subset, policy, len(subset))[:5]  # noqa: E731 (no shortlist)
    assert top_scores(query, rows, policy, 5, memory) == exact(rows)
    built = memory._dream_matrix
    assert top_scores(query, rows[10:40], policy, 5, memory) == exact(rows[10:40])
    assert memory._dream_matrix is built
    policy = {**policy, "vectors": dict(policy["vectors"])}
    top_scores(query, rows, policy, 5, memory)
    assert memory._dream_matrix is not built
