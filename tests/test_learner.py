"""Tests for the agent-batched learner update."""

import copy

import numpy as np
import pytest
import torch

from rlpd_fa import config, learner, types

_OBS = 3
_ACT = 2


class _ZeroRisk:
    """A RiskModel stand-in that predicts zero risk and learns nothing."""

    def prob(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """Returns zeros of shape [S, N]."""
        return torch.zeros(obs.shape[0], obs.shape[1], device=obs.device)

    def update(self, batch: types.Batch) -> dict[str, float]:
        """Does nothing and reports nothing."""
        del batch
        return {}


class _ForbiddenRisk(_ZeroRisk):
    """A RiskModel whose prob must never be consulted."""

    def prob(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """Fails the test if the penalty branch runs."""
        raise AssertionError("prob was called although every lam is zero")


class _ActionRisk(_ZeroRisk):
    """A differentiable RiskModel that depends on the action."""

    def prob(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """Returns a sigmoid of the action sum."""
        del obs
        return torch.sigmoid(act.sum(dim=-1))


def _config(arms, seeds=(0,)) -> config.TrainConfig:
    """Builds a small CPU configuration for tests."""
    return config.TrainConfig(
        task="dummy-v0",
        seeds=seeds,
        arms=arms,
        utd_ratio=2,
        batch_size=8,
        hidden_dims=(16, 16),
        num_qs=3,
        num_min_qs=2,
        device="cpu",
        results_dir=".",
    )


def _batch(num_agents: int, rows: int, seed: int = 0) -> types.Batch:
    """Builds a random batch of shape [S, rows, ...]."""
    gen = torch.Generator().manual_seed(seed)

    def rand(*shape: int) -> torch.Tensor:
        return torch.rand(*shape, generator=gen)

    return {
        "observations": rand(num_agents, rows, _OBS),
        "actions": rand(num_agents, rows, _ACT) * 2 - 1,
        "rewards": rand(num_agents, rows),
        "masks": torch.ones(num_agents, rows),
        "next_observations": rand(num_agents, rows, _OBS),
        "fail_onset": torch.zeros(num_agents, rows),
        "fail_labels": torch.zeros(num_agents, rows),
        "label_valid": torch.zeros(num_agents, rows),
    }


def _make(cfg: config.TrainConfig, risk, seed: int = 0):
    """Builds a learner with deterministic initialization."""
    torch.manual_seed(seed)
    return learner.RLPDLearner(cfg, _OBS, _ACT, risk)


def _actor_params(agent: learner.RLPDLearner) -> list[torch.Tensor]:
    """Returns the actor parameter tensors."""
    return (
        list(agent.actor_trunk.parameters())
        + list(agent.actor_mean.parameters())
        + list(agent.actor_log_std.parameters())
    )


def test_lambda_zero_matches_baseline_exactly():
    """With every lam zero the penalty branch changes nothing at all."""
    cfg = _config(arms=((0.0, 0.0),))
    base = _make(cfg, _ZeroRisk())
    guarded = _make(cfg, _ForbiddenRisk())
    batch = _batch(1, cfg.utd_ratio * cfg.batch_size)
    torch.manual_seed(7)
    base.update(batch)
    torch.manual_seed(7)
    guarded.update(batch)
    for a, b in zip(_actor_params(base), _actor_params(guarded), strict=True):
        assert torch.equal(a, b)
    for a, b in zip(
        base.critic.parameters(), guarded.critic.parameters(), strict=True
    ):
        assert torch.equal(a, b)
    assert torch.equal(base.log_temp, guarded.log_temp)


def test_positive_lambda_changes_actor_gradients():
    """With lam positive the action-dependent risk affects the actor."""
    cfg_zero = _config(arms=((0.0, 0.0),))
    cfg_pos = _config(arms=((0.5, 0.0),))
    base = _make(cfg_zero, _ActionRisk())
    risky = _make(cfg_pos, _ActionRisk())
    batch = _batch(1, cfg_zero.utd_ratio * cfg_zero.batch_size)
    torch.manual_seed(7)
    base.update(batch)
    torch.manual_seed(7)
    metrics = risky.update(batch)
    assert float(np.asarray(metrics["risk_penalty"])[0]) != 0.0
    diffs = [
        not torch.equal(a, b)
        for a, b in zip(_actor_params(base), _actor_params(risky), strict=True)
    ]
    assert any(diffs)


def test_agents_are_independent():
    """Changing agent 1's data leaves agent 0's parameters untouched."""
    cfg = _config(arms=((0.0, 0.0),), seeds=(0, 1))
    agent_a = _make(cfg, _ZeroRisk())
    agent_b = copy.deepcopy(agent_a)
    batch = _batch(2, cfg.utd_ratio * cfg.batch_size)
    altered = {key: value.clone() for key, value in batch.items()}
    altered["observations"][1] += 1.0
    altered["rewards"][1] *= -3.0
    torch.manual_seed(7)
    agent_a.update(batch)
    torch.manual_seed(7)
    agent_b.update(altered)  # type: ignore[arg-type]
    num_qs = cfg.num_qs
    for a, b in zip(
        _actor_params(agent_a), _actor_params(agent_b), strict=True
    ):
        assert torch.equal(a[0], b[0])
        assert not torch.equal(a[1], b[1])
    for a, b in zip(
        agent_a.critic.parameters(), agent_b.critic.parameters(), strict=True
    ):
        assert torch.equal(a[:num_qs], b[:num_qs])
    assert torch.equal(agent_a.log_temp[0], agent_b.log_temp[0])


def test_target_critic_moves_by_polyak_update():
    """Target parameters move toward the online critic after updates."""
    cfg = _config(arms=((0.0, 0.0),))
    agent = _make(cfg, _ZeroRisk())
    before = [p.clone() for p in agent.target_critic.parameters()]
    batch = _batch(1, cfg.utd_ratio * cfg.batch_size)
    agent.update(batch)
    after = list(agent.target_critic.parameters())
    assert any(
        not torch.equal(a, b) for a, b in zip(before, after, strict=True)
    )
    for p in agent.target_critic.parameters():
        assert not p.requires_grad


def test_short_training_on_random_data_runs():
    """Several consecutive updates on random data stay finite."""
    cfg = _config(arms=((0.0, 0.0), (0.3, 0.0)), seeds=(0, 1))
    agent = _make(cfg, _ActionRisk())
    for i in range(5):
        metrics = agent.update(
            _batch(4, cfg.utd_ratio * cfg.batch_size, seed=i)
        )
    for key, value in metrics.items():
        assert np.all(np.isfinite(np.asarray(value))), key
    actions = agent.act(np.zeros((4, _OBS), dtype=np.float32))
    assert actions.shape == (4, _ACT)
    assert np.all(np.abs(actions) <= 1.0)


def test_update_rejects_indivisible_batches():
    """A batch not divisible by the UTD ratio is refused."""
    cfg = _config(arms=((0.0, 0.0),))
    agent = _make(cfg, _ZeroRisk())
    with pytest.raises(ValueError):
        agent.update(_batch(1, cfg.utd_ratio * cfg.batch_size + 1))
