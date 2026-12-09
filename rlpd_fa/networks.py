"""Agent-batched network modules.

Every module carries a leading agent (or agent-times-ensemble) dimension
so one process trains S independent agents in lockstep, per
``docs/implementation_spec.md`` section 5. Architectures mirror the
reference MLPs in ``reference/upstream_jax/rlpd/networks/mlp.py``: per
hidden layer Dense -> optional LayerNorm -> ReLU with Xavier-uniform
kernels and zero biases, and the final hidden layer also activated.
Normalization parameters are per member, so no parameter is shared
between members and gradients for one member never depend on another
member's data.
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
        weight = torch.empty(num_members, in_dim, out_dim)
        for member in range(num_members):
            # Per-member init matches the reference, where every ensemble
            # member is initialized independently (split_rngs in
            # reference/upstream_jax/rlpd/networks/ensemble.py).
            nn.init.xavier_uniform_(weight[member])
        self.weight = nn.Parameter(weight)
        self.bias = nn.Parameter(torch.zeros(num_members, 1, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applies each member's affine map to its own rows.

        Args:
            x: Float tensor of shape [B, N, in_dim].

        Returns:
            Float tensor of shape [B, N, out_dim].
        """
        return torch.baddbmm(self.bias, x, self.weight)


class BatchedLayerNorm(nn.Module):
    """Layer normalization with per-member affine parameters.

    Matches flax ``nn.LayerNorm`` defaults (eps 1e-6, learned scale and
    bias). A shared ``torch.nn.LayerNorm`` would tie members together
    through its affine parameters, which would break member independence.

    Attributes:
        scale: Float parameter of shape [B, 1, dim], initialized to one.
        bias: Float parameter of shape [B, 1, dim], initialized to zero.
    """

    def __init__(self, num_members: int, dim: int, eps: float = 1e-6):
        """Creates per-member scale and bias.

        Args:
            num_members: Leading member count B.
            dim: Normalized feature size.
            eps: Variance epsilon, matching the flax default.
        """
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(num_members, 1, dim))
        self.bias = nn.Parameter(torch.zeros(num_members, 1, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalizes the last dimension per row.

        Args:
            x: Float tensor of shape [B, N, dim].

        Returns:
            Float tensor of shape [B, N, dim].
        """
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        normed = (x - mean) * torch.rsqrt(var + self.eps)
        return normed * self.scale + self.bias


class BatchedMLP(nn.Module):
    """An MLP of BatchedLinear layers matching the reference trunk.

    Per hidden layer: BatchedLinear -> optional BatchedLayerNorm -> ReLU,
    with the final hidden layer also normalized and activated
    (``activate_final`` in the reference MLP). The optional output head
    is a plain BatchedLinear with no activation.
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
        layers: list[nn.Module] = []
        prev = in_dim
        for width in hidden_dims:
            layers.append(BatchedLinear(num_members, prev, width))
            if use_layer_norm:
                layers.append(BatchedLayerNorm(num_members, width))
            layers.append(nn.ReLU())
            prev = width
        if out_dim is not None:
            layers.append(BatchedLinear(num_members, prev, out_dim))
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Runs the trunk (and head, if configured).

        Args:
            x: Float tensor of shape [B, N, in_dim].

        Returns:
            Float tensor of shape [B, N, out_dim] when a head is
            configured, else [B, N, hidden_dims[-1]].
        """
        return self.layers(x)
