"""Tests for member independence of the batched network modules."""

import torch

from rlpd_fa import networks


def test_forward_independence():
    """Changing one member's input leaves another member's output alone."""
    torch.manual_seed(0)
    mlp = networks.BatchedMLP(2, 4, (8, 8), out_dim=1, use_layer_norm=True)
    x = torch.randn(2, 5, 4)
    out_a = mlp(x)
    x_changed = x.clone()
    x_changed[1] += 10.0
    out_b = mlp(x_changed)
    assert torch.equal(out_a[0], out_b[0])
    assert not torch.equal(out_a[1], out_b[1])


def test_gradient_independence():
    """A loss on member 0 produces zero gradients for member 1."""
    torch.manual_seed(0)
    mlp = networks.BatchedMLP(2, 4, (8, 8), out_dim=1, use_layer_norm=True)
    x = torch.randn(2, 5, 4)
    loss = mlp(x)[0].sum()
    loss.backward()
    for param in mlp.parameters():
        grad = param.grad
        assert grad is not None
        assert torch.all(grad[1] == 0)
    first = next(mlp.parameters()).grad
    assert first is not None
    assert torch.any(first[0] != 0)


def test_member_initializations_differ():
    """Members are initialized independently, as in the reference."""
    torch.manual_seed(0)
    layer = networks.BatchedLinear(2, 4, 4)
    assert not torch.equal(layer.weight[0], layer.weight[1])
