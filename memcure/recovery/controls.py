from __future__ import annotations

from memcure.recovery.base import (
    RecoveryCost,
    RecoveryResult,
)
from memcure.recovery.llm_auditor import LLMAuditor


class Unreported:
    def __init__(self, name, replays=False):
        self.name, self.replays = name, replays

    def recover(self, inputs):
        return RecoveryResult(
            inputs.state,
            (),
            cost=RecoveryCost(llm_calls=0, input_tokens=0, output_tokens=0),
            diagnostics={
                "method": self.name,
                "outcome": "no_reported_failure",
                "information_access": "reported_failure_feedback" + ("+agent_replay" if self.replays else ""),
            },
        )


def register_controls(registry):
    registry.register("recovery", "llm_auditor", lambda config, context: LLMAuditor(context.backbone, **config.params))
    from memcure.recovery.memcure import MemCure

    registry.register("recovery", "memcure", lambda config, context: MemCure(context.backbone, **config.params))
    from memcure.recovery.dream import register_baselines

    register_baselines(registry)
