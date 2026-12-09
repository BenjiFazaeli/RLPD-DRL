"""Batched failure-probability predictor.

Implements the RiskModel protocol of ``rlpd_fa/types.py``: a per-agent
classifier over (observation, action) pairs whose ``prob`` output is
differentiable with respect to the action input while creating no
gradients on its own parameters, trained supervised on valid labeled
rows.
"""

import torch

from rlpd_fa import types


class BatchedRiskModel:
    """RiskModel over S agents with stacked parameters."""

    def __init__(
        self,
        num_agents: int,
        obs_dim: int,
        act_dim: int,
        hidden_dims: tuple[int, ...],
        lr: float,
        device: torch.device,
    ):
        """Builds the stacked classifier and its optimizer.

        Args:
            num_agents: Agent count S.
            obs_dim: Observation size.
            act_dim: Action size.
            hidden_dims: Hidden layer widths.
            lr: Adam learning rate.
            device: Device for parameters and buffers.
        """
        raise NotImplementedError

    def prob(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """Predicts failure probabilities per the RiskModel protocol.

        Args:
            obs: Float tensor of shape [S, N, obs_dim].
            act: Float tensor of shape [S, N, act_dim]; gradients flow to
                this input only.

        Returns:
            Float tensor of shape [S, N] with probabilities in [0, 1].
        """
        raise NotImplementedError

    def update(self, batch: types.Batch) -> dict[str, float]:
        """Runs one supervised step on the batch's valid rows.

        Args:
            batch: A sampled training batch; rows with
                ``label_valid == 0`` are excluded from the loss.

        Returns:
            Scalar diagnostics including the prediction loss and the
            batch base rate, keyed by metric name.
        """
        raise NotImplementedError
