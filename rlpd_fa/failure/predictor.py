"""Batched failure-probability predictor.

Implements the RiskModel protocol of ``rlpd_fa/types.py``: a per-agent
classifier over (observation, action) pairs whose ``prob`` output is
differentiable with respect to the action input while creating no
gradients on its own parameters, trained supervised on valid labeled
rows with binary cross-entropy.
"""

import numpy as np
import torch
from torch.nn import functional

from rlpd_fa import networks, types
from rlpd_fa.failure import metrics as metrics_module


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
        self._net = networks.BatchedMLP(
            num_agents, obs_dim + act_dim, hidden_dims, out_dim=1
        ).to(device)
        self._opt = torch.optim.Adam(self._net.parameters(), lr=lr)

    def _logits(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """Runs the classifier.

        Args:
            obs: Float tensor of shape [S, N, obs_dim].
            act: Float tensor of shape [S, N, act_dim].

        Returns:
            Float tensor of logits of shape [S, N].
        """
        x = torch.cat([obs, act], dim=-1)
        return self._net(x).squeeze(-1)

    def prob(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """Predicts failure probabilities per the RiskModel protocol.

        The forward pass runs through detached copies of the parameters,
        so a backward pass through the output reaches the action input
        but never accumulates gradients on the model, keeping the actor
        optimizer and this model's optimizer fully separate.

        Args:
            obs: Float tensor of shape [S, N, obs_dim].
            act: Float tensor of shape [S, N, act_dim]; gradients flow to
                this input only.

        Returns:
            Float tensor of shape [S, N] with probabilities in [0, 1].
        """
        detached = {
            name: parameter.detach()
            for name, parameter in self._net.named_parameters()
        }
        x = torch.cat([obs, act], dim=-1)
        logits = torch.func.functional_call(self._net, detached, (x,))
        return torch.sigmoid(logits.squeeze(-1))

    def update(self, batch: types.Batch) -> dict[str, float]:
        """Runs one supervised step on the batch's valid rows.

        Rows with ``label_valid == 0`` are excluded from the loss; an
        agent with no valid rows contributes zero loss and keeps its
        parameters unchanged by that step.

        Args:
            batch: A sampled training batch.

        Returns:
            Per-agent arrays for the prediction loss, the valid-row base
            rate, and the threshold-free classification metrics, keyed
            by metric name.
        """
        obs = batch["observations"]
        act = batch["actions"]
        labels = batch["fail_labels"]
        valid = batch["label_valid"]
        logits = self._logits(obs, act)
        element_loss = functional.binary_cross_entropy_with_logits(
            logits, labels, reduction="none"
        )
        counts = valid.sum(dim=1).clamp(min=1.0)
        per_agent = (element_loss * valid).sum(dim=1) / counts
        self._opt.zero_grad(set_to_none=True)
        per_agent.sum().backward()
        self._opt.step()

        num_agents = obs.shape[0]
        out: dict[str, np.ndarray] = {
            "pred_loss": per_agent.detach().cpu().numpy(),
            "pred_base_rate": np.full(num_agents, np.nan),
            "pred_auroc": np.full(num_agents, np.nan),
            "pred_auprc": np.full(num_agents, np.nan),
            "pred_brier": np.full(num_agents, np.nan),
        }
        probs = torch.sigmoid(logits).detach().cpu().numpy()
        labels_np = labels.cpu().numpy()
        valid_np = valid.cpu().numpy().astype(bool)
        for agent in range(num_agents):
            mask = valid_np[agent]
            if not mask.any():
                continue
            scores = metrics_module.classification_metrics(
                probs[agent][mask], labels_np[agent][mask]
            )
            for key, value in scores.items():
                out[key][agent] = value
        return out  # type: ignore[return-value]
