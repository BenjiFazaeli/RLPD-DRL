"""Agent-batched network modules.

Every module carries a leading agent (or agent-times-ensemble) dimension
so one process trains S independent agents in lockstep, per
``docs/implementation_spec.md`` section 5. Architectures mirror the
reference MLPs in ``reference/upstream_jax/rlpd/networks/mlp.py``: per
hidden layer Dense -> optional LayerNorm -> ReLU with Xavier-uniform
kernels and zero biases, and the final hidden layer also activated.
"""

import torch
from torch import nn


class BatchedLinear(nn.Module):
    """A linear layer applied independently per leading batch member.

    Mirrors stacking B independent ``nn.Linear`` layers: weights have a
    leading member dimension and inputs are matched by that dimension.

    Attributes:
        weight: Float parameter of shape [B, in_dim, out_dim].
        bias: Float parameter of shape [B, 1, out_dim].
    """

    def __init__(self, num_members: int, in_dim: int, out_dim: int):
        """Initializes per-member Xavier-uniform weights and zero biases.

        Args:
            num_members: Leading member count B (agents, or agents times
                ensemble members for critics).
            in_dim: Input feature size.
            out_dim: Output feature size.
        """
        super().__init__()
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applies each member's affine map to its own rows.

        Args:
            x: Float tensor of shape [B, N, in_dim].

        Returns:
            Float tensor of shape [B, N, out_dim].
        """
        raise NotImplementedError


class BatchedMLP(nn.Module):
    """An MLP of BatchedLinear layers matching the reference trunk.

    Per hidden layer: BatchedLinear -> optional LayerNorm -> ReLU, with
    the final hidden layer also normalized and activated
    (``activate_final`` in the reference MLP).
    """

    def __init__(
        self,
        num_members: int,
        in_dim: int,
        hidden_dims: tuple[int, ...],
        out_dim: int | None = None,
        use_layer_norm: bool = False,
    ):
        """Builds the trunk and the optional unactivated output head.

        Args:
            num_members: Leading member count B.
            in_dim: Input feature size.
            hidden_dims: Hidden layer widths.
            out_dim: Optional output head size; None returns trunk
                features.
            use_layer_norm: Whether hidden layers use LayerNorm before
                ReLU.
        """
        super().__init__()
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Runs the trunk (and head, if configured).

        Args:
            x: Float tensor of shape [B, N, in_dim].

        Returns:
            Float tensor of shape [B, N, out_dim] when a head is
            configured, else [B, N, hidden_dims[-1]].
        """
        raise NotImplementedError
