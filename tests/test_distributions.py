"""Tests for the tanh-squashed Gaussian against a reference."""

import torch

from rlpd_fa import distributions


def test_log_prob_matches_torch_reference():
    """Sampled log-probs match torch.distributions to high precision."""
    torch.manual_seed(0)
    mean = torch.randn(3, 7, 4)
    log_std = torch.randn(3, 7, 4) * 0.5 - 0.5
    dist = distributions.TanhNormal(mean, log_std)
    actions, log_probs = dist.rsample_with_log_prob()

    reference = torch.distributions.TransformedDistribution(
        torch.distributions.Independent(
            torch.distributions.Normal(mean, log_std.exp()), 1
        ),
        [torch.distributions.transforms.TanhTransform(cache_size=1)],
    )
    expected = reference.log_prob(actions.clamp(-1 + 1e-6, 1 - 1e-6))
    assert torch.allclose(log_probs, expected, atol=1e-4)


def test_log_std_is_clipped():
    """Log-std outside the reference bounds [-20, 2] is clamped."""
    mean = torch.zeros(1, 1, 2)
    dist = distributions.TanhNormal(mean, torch.full((1, 1, 2), 11.0))
    assert torch.all(dist.log_std == 2.0)


def test_mode_is_tanh_of_mean():
    """The deterministic action equals tanh of the pre-tanh mean."""
    mean = torch.randn(2, 3, 4)
    dist = distributions.TanhNormal(mean, torch.zeros_like(mean))
    assert torch.allclose(dist.mode(), torch.tanh(mean))


def test_actions_are_reparameterized():
    """Gradients reach the mean through sampled actions."""
    mean = torch.zeros(1, 2, 3, requires_grad=True)
    dist = distributions.TanhNormal(mean, torch.zeros(1, 2, 3))
    actions, _ = dist.rsample_with_log_prob()
    actions.sum().backward()
    assert mean.grad is not None
    assert torch.any(mean.grad != 0)
