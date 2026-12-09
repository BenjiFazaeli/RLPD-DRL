"""Tanh-squashed Gaussian policy head.

Mirrors ``reference/upstream_jax/rlpd/distributions/tanh_normal.py`` and
``tanh_transformed.py``: a diagonal Gaussian with state-dependent log-std
clipped to [-20, 2], squashed through tanh, with log-probabilities
corrected by the change of variables and the mode equal to
``tanh(mean)``.
"""

import torch


class TanhNormal:
    """A tanh-transformed diagonal Gaussian over actions.

    Attributes:
        mean: Float tensor of shape [S, N, act_dim]; pre-tanh mean.
        log_std: Float tensor of shape [S, N, act_dim]; clipped pre-tanh
            log standard deviation.
    """

    def __init__(self, mean: torch.Tensor, log_std: torch.Tensor):
        """Stores the pre-tanh parameters.

        Args:
            mean: Float tensor of shape [S, N, act_dim].
            log_std: Float tensor of shape [S, N, act_dim], already
                clipped to the reference bounds [-20, 2].
        """
        raise NotImplementedError

    def rsample_with_log_prob(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Draws reparameterized actions with their log-probabilities.

        Returns:
            A tuple (actions, log_probs): actions of shape
            [S, N, act_dim] in (-1, 1) with gradients to the parameters,
            and log_probs of shape [S, N] summed over action dimensions
            with the tanh change-of-variables correction.
        """
        raise NotImplementedError

    def mode(self) -> torch.Tensor:
        """Returns the deterministic evaluation action ``tanh(mean)``.

        Returns:
            Float tensor of shape [S, N, act_dim] in (-1, 1).
        """
        raise NotImplementedError
