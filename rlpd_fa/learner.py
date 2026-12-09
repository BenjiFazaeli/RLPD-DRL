"""Agent-batched SAC learner matching the reference RLPD update.

Mirrors ``reference/upstream_jax/rlpd/agents/sac/sac_learner.py`` as
recorded in ``docs/upstream_spec.md``: per environment step the critic
updates on ``utd_ratio`` consecutive mini-batches, then the actor and
temperature update once on the last mini-batch; the actor loss uses the
ensemble-mean Q plus the failure penalty
``lam * kappa * prob(s, a_pi)`` from ``docs/implementation_spec.md``
section 7, which must vanish exactly at ``lam = 0``.
"""

import numpy as np

from rlpd_fa import config, types


class RLPDLearner:
    """S independent SAC agents trained in lockstep on stacked tensors.

    Every parameter carries a leading agent dimension (critics
    [S * E, ...]); per-agent losses are summed so plain Adam keeps the
    agents independent, per ``docs/implementation_spec.md`` section 5.
    """

    def __init__(
        self,
        cfg: config.TrainConfig,
        obs_dim: int,
        act_dim: int,
        risk_model: types.RiskModel,
    ):
        """Builds actor, critics, targets, temperatures, and optimizers.

        Args:
            cfg: The training configuration.
            obs_dim: Observation size.
            act_dim: Action size.
            risk_model: The batched failure predictor used by the actor
                penalty and updated alongside the agents.
        """
        raise NotImplementedError

    def act(self, obs: np.ndarray, evaluate: bool = False) -> np.ndarray:
        """Chooses actions for all agents.

        Args:
            obs: Float array of shape [S, obs_dim].
            evaluate: True uses the deterministic mode; False samples.

        Returns:
            Float array of shape [S, act_dim] in [-1, 1].
        """
        raise NotImplementedError

    def update(self, batch: types.Batch) -> dict[str, float]:
        """Runs one full RLPD update on a UTD-sized batch.

        Slices the batch into ``utd_ratio`` consecutive mini-batches,
        updates the critics on each (with target subsampling and Polyak
        updates), then updates actor, temperature, and the risk model on
        the last mini-batch.

        Args:
            batch: Tensors of shape [S, utd_ratio * batch_size, ...].

        Returns:
            Scalar diagnostics (losses, q_mean, entropy, temperature,
            risk_penalty, predictor metrics), keyed by metric name.
        """
        raise NotImplementedError
