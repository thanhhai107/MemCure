"""EHRAgent native recovery state boundaries."""


def test_delete_records_uses_one_batch_when_the_backend_has_one():
    from memcure.memory.access.deletion import delete_records

    class Batched:
        def __init__(self):
            self.calls = []

        def delete_many(self, ids):
            self.calls.append(ids)

        def delete(self, identifier):
            raise AssertionError("per-record delete on a batching backend")

    memory, seen = Batched(), []
    delete_records(memory, ["a", "b", "c"], seen.append)
    assert memory.calls == [("a", "b", "c")] and seen == [3]
