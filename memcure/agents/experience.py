"""Owner-declared EHR experience records.

The descriptor retains the question and consumed revisions, never reference
answers or a hidden copy of the solution. Code remains in native memory.
"""

from memcure.agents.trajectory import identity, memory_version
from memcure.core.errors import PluginContractError


def content(experience):
    return "Question: {question}\nKnowledge:\n{knowledge}\nSolution:\n{code}".format(**experience)


def record(agent, row, experience, inputs=(), input_origins=None):
    """Only the owned producer declares kinds; native rewrites are not guessed."""
    if row.content != content(experience):
        return False
    descriptor = {"kind": "ehr_experience", "question": experience["question"],
        "inputs": {f"read_{index}": value for index, value in enumerate(dict.fromkeys(inputs))},
        "input_origins": input_origins or {}}
    actual = agent.memory.get(row.id)
    if actual.content != row.content:
        raise PluginContractError("EHR experience changed before contract registration")
    from memcure.memory.access.keys import bind_retrieval_key
    bind_retrieval_key(agent.memory, actual, descriptor["question"])
    if agent.memory.trace is not None:
        from memcure.core.trace import EventType, TraceEvent
        trace = agent.memory.trace
        for reference, sources in descriptor["input_origins"].items():
            trace.record(TraceEvent(trace.run_id, EventType.DERIVED_MEMORY_CREATE, reference, tuple(sources),
                backend=row.backend, payload={"observer": "backend_reported_fact_origins_at_ehr_read"}))
        trace.record(TraceEvent(trace.run_id, EventType.DERIVED_MEMORY_CREATE,
            memory_version(row.id, row.content), tuple(descriptor["inputs"].values()), memory_ids=(row.id,), backend=row.backend,
            payload={"observer": "owner_recorded_ehr_experience", "repair_descriptor_sha256": identity(descriptor)}))
    return True
