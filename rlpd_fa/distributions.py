"""Tanh-squashed Gaussian policy head.

Mirrors ``reference/upstream_jax/rlpd/distributions/tanh_normal.py`` and
``tanh_transformed.py``: a diagonal Gaussian with state-dependent log-std
clipped to [-20, 2], squashed through tanh, with log-probabilities
corrected by the change of variables and the mode equal to
``tanh(mean)``.
"""

import math

import torch
from torch.nn import functional

LOG_STD_MIN = -20.0
LOG_STD_MAX = 2.0


class TanhNormal:
    """A tanh-transformed diagonal Gaussian over actions.

    Attributes:
        mean: Float tensor of shape [S, N, act_dim]; pre-tanh mean.
        log_std: Float tensor of shape [S, N, act_dim]; clipped pre-tanh
            log standard deviation.
    """

    def __init__(self, mean: torch.Tensor, log_std: torch.Tensor):
        """Stores the pre-tanh parameters, clipping the log-std.

        Args:
            mean: Float tensor of shape [S, N, act_dim].
            log_std: Float tensor of shape [S, N, act_dim]; clipped here
                to the reference bounds [-20, 2].
        """
        self.mean = mean
        self.log_std = torch.clamp(log_std, LOG_STD_MIN, LOG_STD_MAX)

    def rsample_with_log_prob(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Draws reparameterized actions with their log-probabilities.

        The tanh change-of-variables term uses the identity
        ``log(1 - tanh(x)^2) = 2 (log 2 - x - softplus(-2x))``, which is
        numerically stable for large ``|x|``.

        Returns:
            A tuple (actions, log_probs): actions of shape
            [S, N, act_dim] in (-1, 1) with gradients to the parameters,
            and log_probs of shape [S, N] summed over action dimensions
            with the tanh change-of-variables correction.
        """
        std = self.log_std.exp()
        noise = torch.randn_like(self.mean)
        pre_tanh = self.mean + std * noise
        actions = torch.tanh(pre_tanh)
        gauss_log_prob = (
            -0.5 * noise.pow(2) - self.log_std - 0.5 * math.log(2 * math.pi)
        )
        correction = 2.0 * (
            math.log(2.0) - pre_tanh - functional.softplus(-2.0 * pre_tanh)
        )
        log_probs = (gauss_log_prob - correction).sum(dim=-1)
        return actions, log_probs

    def mode(self) -> torch.Tensor:
        """Returns the deterministic evaluation action ``tanh(mean)``.

        Returns:
            Float tensor of shape [S, N, act_dim] in (-1, 1).
        """
        return torch.tanh(self.mean)
