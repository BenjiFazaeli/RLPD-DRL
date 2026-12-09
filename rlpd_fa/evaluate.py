"""Policy evaluation with deterministic actions.

Mirrors ``reference/upstream_jax/rlpd/evaluation.py``: episodes run with
mode actions, and results add success and failure rates per
``docs/implementation_spec.md`` section 8.
"""

from rlpd_fa import learner as learner_module
from rlpd_fa import types


def evaluate(
    learner: learner_module.RLPDLearner,
    envs: list[types.EnvAdapter],
    num_episodes: int,
) -> dict[str, list[float]]:
    """Evaluates every agent on its own environment.

    Args:
        learner: The trained learner providing mode actions.
        envs: One evaluation environment per agent, seeded with
            seed + 42 as in the reference.
        num_episodes: Episodes per agent.

    Returns:
        Per-agent lists keyed by metric: return, success_rate, and
        failure_rate (an episode counts as failed if any step enters a
        failed state).
    """
    raise NotImplementedError
