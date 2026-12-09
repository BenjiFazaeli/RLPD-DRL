"""Tests for the frozen interfaces and configuration overrides."""

import numpy as np
import torch

from rlpd_fa import config, types


def _offline_arrays(num_rows: int) -> dict[str, np.ndarray]:
    """Builds consistent OfflineData field arrays.

    Args:
        num_rows: Transition count T.

    Returns:
        One array per OfflineData field, keyed by field name.
    """
    float_keys = [
        "observations",
        "actions",
        "rewards",
        "masks",
        "next_observations",
        "fail_onset",
        "fail_labels",
        "label_valid",
    ]
    bool_keys = ["failed_cur", "failed_next", "episode_ends", "terminals"]
    arrays: dict[str, np.ndarray] = {}
    for key in float_keys:
        if key in ("observations", "next_observations"):
            arrays[key] = np.zeros((num_rows, 3), dtype=np.float32)
        elif key == "actions":
            arrays[key] = np.zeros((num_rows, 2), dtype=np.float32)
        else:
            arrays[key] = np.zeros((num_rows,), dtype=np.float32)
    for key in bool_keys:
        arrays[key] = np.zeros((num_rows,), dtype=bool)
    return arrays


def test_offline_data_constructs():
    """OfflineData accepts a consistent set of arrays."""
    data = types.OfflineData(**_offline_arrays(num_rows=5))
    assert data.observations.shape == (5, 3)
    assert data.terminals.dtype == bool


def test_batch_constructs():
    """Batch accepts [S, N, ...] tensors under its declared keys."""
    s, n = 2, 4
    batch: types.Batch = {
        "observations": torch.zeros(s, n, 3),
        "actions": torch.zeros(s, n, 2),
        "rewards": torch.zeros(s, n),
        "masks": torch.ones(s, n),
        "next_observations": torch.zeros(s, n, 3),
        "fail_onset": torch.zeros(s, n),
        "fail_labels": torch.zeros(s, n),
        "label_valid": torch.zeros(s, n),
    }
    assert set(batch) == set(types.Batch.__annotations__)
    assert batch["masks"].shape == (s, n)


def test_antmaze_overrides_apply():
    """AntMaze tasks get the README overrides and the reward shift."""
    cfg = config.TrainConfig(task="antmaze-umaze-v2")
    assert cfg.backup_entropy is False
    assert cfg.hidden_dims == (256, 256, 256)
    assert cfg.num_min_qs == 1
    assert cfg.horizon == 20
    assert cfg.reward_shift == -1.0


def test_pen_overrides_apply():
    """Adroit pen tasks keep num_min_qs=2 and use horizon 10."""
    cfg = config.TrainConfig(task="pen-binary-v0")
    assert cfg.backup_entropy is False
    assert cfg.hidden_dims == (256, 256, 256)
    assert cfg.num_min_qs == 2
    assert cfg.horizon == 10
    assert cfg.reward_shift == 0.0


def test_non_overridden_task_keeps_defaults():
    """Tasks without overrides keep the reference defaults."""
    cfg = config.TrainConfig(task="halfcheetah-expert-v2")
    assert cfg.backup_entropy is True
    assert cfg.hidden_dims == (256, 256)
    assert cfg.num_min_qs == 2


def test_from_args_builds_arms():
    """from_args maps named arms to coefficients and applies --lam."""
    cfg = config.TrainConfig.from_args(
        [
            "--task",
            "antmaze-umaze-v2",
            "--arms",
            "baseline",
            "failure_aware",
            "--lam",
            "1.0",
            "--seeds",
            "0",
            "1",
        ]
    )
    assert cfg.arms == ((0.0, 0.0), (1.0, 0.0))
    assert cfg.seeds == (0, 1)
    assert cfg.num_agents == 4
