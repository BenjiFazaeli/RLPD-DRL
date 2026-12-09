"""Tests for failure labels, the risk model, and the metrics."""

import numpy as np
import pytest
import torch

from rlpd_fa.failure import labels, metrics, predictor

_FALSE = np.zeros(6, dtype=bool)


def test_label_in_window_failure():
    """A failure inside the horizon labels earlier steps positive."""
    failed_next = np.array([0, 0, 0, 1, 0, 0], dtype=bool)
    out, valid = labels.label_episode(_FALSE, failed_next, False, 2)
    # s_4 is failed, so transitions 2 and 3 see it within two steps.
    assert out.tolist() == [0, 0, 1, 1, 0, 0]
    assert valid[2] == 1.0 and valid[3] == 1.0


def test_label_safe_observed_window():
    """Fully observed safe windows are valid negatives."""
    out, valid = labels.label_episode(_FALSE, _FALSE, False, 2)
    assert out.sum() == 0
    # The last transition with a full window is t = L - H = 4.
    assert valid.tolist() == [1, 1, 1, 1, 1, 0]


def test_label_truncation_invalidates_tail():
    """A truncated episode leaves unobserved windows invalid."""
    out, valid = labels.label_episode(_FALSE, _FALSE, False, 4)
    assert valid.tolist() == [1, 1, 1, 0, 0, 0]
    assert out.sum() == 0


def test_label_termination_closes_windows():
    """True termination makes the tail valid negatives."""
    out, valid = labels.label_episode(_FALSE, _FALSE, True, 4)
    assert valid.tolist() == [1, 1, 1, 1, 1, 1]
    assert out.sum() == 0


def test_label_already_failed_is_invalid():
    """Transitions whose current state is failed are excluded."""
    failed_cur = np.array([0, 0, 1, 1, 1, 1], dtype=bool)
    failed_next = np.array([0, 1, 1, 1, 1, 1], dtype=bool)
    out, valid = labels.label_episode(failed_cur, failed_next, False, 3)
    assert valid[2:].sum() == 0
    assert out[0] == 1.0 and out[1] == 1.0


def test_compute_labels_matches_per_episode():
    """Dataset labeling equals per-episode labeling on each segment."""
    rng = np.random.default_rng(0)
    failed_next = rng.random(50) < 0.2
    failed_cur = np.concatenate([[False], failed_next[:-1]])
    episode_ends = np.zeros(50, dtype=bool)
    episode_ends[[14, 29, 49]] = True
    terminals = np.zeros(50, dtype=bool)
    terminals[29] = True
    out, valid = labels.compute_labels(
        failed_cur, failed_next, episode_ends, terminals, 5
    )
    start = 0
    for end in (14, 29, 49):
        seg = slice(start, end + 1)
        seg_out, seg_valid = labels.label_episode(
            failed_cur[seg], failed_next[seg], bool(terminals[end]), 5
        )
        assert np.array_equal(out[seg], seg_out)
        assert np.array_equal(valid[seg], seg_valid)
        start = end + 1


def _batch(num_agents: int, rows: int) -> dict:
    """Builds a labeled random batch."""
    gen = torch.Generator().manual_seed(0)
    obs = torch.rand(num_agents, rows, 3, generator=gen)
    act = torch.rand(num_agents, rows, 2, generator=gen) * 2 - 1
    labels_t = (obs.sum(dim=-1) > 1.5).float()
    return {
        "observations": obs,
        "actions": act,
        "rewards": torch.zeros(num_agents, rows),
        "masks": torch.ones(num_agents, rows),
        "next_observations": obs.clone(),
        "fail_onset": torch.zeros(num_agents, rows),
        "fail_labels": labels_t,
        "label_valid": torch.ones(num_agents, rows),
    }


def _model(num_agents: int = 2) -> predictor.BatchedRiskModel:
    """Builds a small risk model."""
    torch.manual_seed(0)
    return predictor.BatchedRiskModel(
        num_agents, 3, 2, (16, 16), lr=1e-3, device=torch.device("cpu")
    )


def test_prob_gradients_reach_action_not_parameters():
    """Prob differentiates through the action and never the model."""
    model = _model()
    obs = torch.rand(2, 5, 3)
    act = torch.rand(2, 5, 2, requires_grad=True)
    prob = model.prob(obs, act)
    assert torch.all(prob >= 0) and torch.all(prob <= 1)
    prob.sum().backward()
    assert act.grad is not None
    assert torch.any(act.grad != 0)
    for parameter in model._net.parameters():
        assert parameter.grad is None


def test_update_trains_parameters_and_reports():
    """The supervised step changes parameters and reports metrics."""
    model = _model()
    before = [p.clone() for p in model._net.parameters()]
    batch = _batch(2, 64)
    out = model.update(batch)
    after = list(model._net.parameters())
    assert any(
        not torch.equal(a, b) for a, b in zip(before, after, strict=True)
    )
    assert np.all(np.isfinite(np.asarray(out["pred_loss"])))
    assert np.all(np.asarray(out["pred_base_rate"]) >= 0)


def test_update_ignores_invalid_rows():
    """An agent with no valid rows keeps its parameters."""
    model = _model()
    batch = _batch(2, 32)
    batch["label_valid"][1] = 0.0
    before = [p[1].clone() for p in model._net.parameters()]
    out = model.update(batch)
    after = [p[1] for p in model._net.parameters()]
    assert all(torch.equal(a, b) for a, b in zip(before, after, strict=True))
    assert np.isnan(np.asarray(out["pred_auroc"])[1])


def test_metrics_single_class_is_nan():
    """Single-class batches give NaN ranking metrics, finite Brier."""
    out = metrics.classification_metrics(
        np.array([0.2, 0.8]), np.array([0.0, 0.0])
    )
    assert np.isnan(out["pred_auroc"])
    assert np.isnan(out["pred_auprc"])
    assert out["pred_brier"] == pytest.approx((0.04 + 0.64) / 2)
    assert out["pred_base_rate"] == 0.0


def test_metrics_perfect_separation():
    """Perfectly separated scores give AUROC 1."""
    out = metrics.classification_metrics(
        np.array([0.1, 0.2, 0.8, 0.9]), np.array([0.0, 0.0, 1.0, 1.0])
    )
    assert out["pred_auroc"] == 1.0
    assert out["pred_auprc"] == 1.0
