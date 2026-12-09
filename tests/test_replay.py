"""Tests for replay storage and the mixed offline/online sampler."""

import numpy as np
import torch

from rlpd_fa import replay, types


def _offline_data(num_rows: int, value: float) -> types.OfflineData:
    """Builds a constant-valued offline dataset.

    Args:
        num_rows: Transition count T.
        value: Fill value distinguishing offline rows from online rows.

    Returns:
        The dataset.
    """
    full = np.full((num_rows,), value, dtype=np.float32)
    vec = np.full((num_rows, 2), value, dtype=np.float32)
    return types.OfflineData(
        observations=vec,
        actions=vec.copy(),
        rewards=full,
        masks=np.ones(num_rows, dtype=np.float32),
        next_observations=vec.copy(),
        fail_onset=np.zeros(num_rows, dtype=np.float32),
        fail_labels=np.zeros(num_rows, dtype=np.float32),
        label_valid=np.ones(num_rows, dtype=np.float32),
        failed_cur=np.zeros(num_rows, dtype=bool),
        failed_next=np.zeros(num_rows, dtype=bool),
        episode_ends=np.zeros(num_rows, dtype=bool),
        terminals=np.zeros(num_rows, dtype=bool),
    )


def _online_rows(num_agents: int, value: float) -> dict[str, np.ndarray]:
    """Builds one constant-valued transition per agent."""
    vec = np.full((num_agents, 2), value, dtype=np.float32)
    scalar = np.full((num_agents,), value, dtype=np.float32)
    return {
        "observations": vec,
        "actions": vec.copy(),
        "next_observations": vec.copy(),
        "rewards": scalar,
        "masks": np.ones(num_agents, dtype=np.float32),
        "fail_onset": np.zeros(num_agents, dtype=np.float32),
        "fail_labels": np.zeros(num_agents, dtype=np.float32),
        "label_valid": np.zeros(num_agents, dtype=np.float32),
    }


def test_interleave_offline_even_online_odd():
    """Offline rows land at even indices and online rows at odd ones."""
    online = replay.OnlineReplay(2, 16, obs_dim=2, act_dim=2, seed=0)
    online.insert(_online_rows(2, value=2.0))
    offline = replay.OfflineSampler(_offline_data(8, value=1.0), seed=0)
    batch = replay.mixed_sample(
        offline,
        online,
        num_rows=8,
        reward_shift=0.0,
        shaping_coefs=torch.zeros(2),
        device=torch.device("cpu"),
    )
    obs = batch["observations"]
    assert torch.all(obs[:, 0::2] == 1.0)
    assert torch.all(obs[:, 1::2] == 2.0)


def test_reward_shift_and_shaping_apply_at_sampling_time():
    """Rewards get the shift and per-agent shaping, stored rows do not."""
    online = replay.OnlineReplay(2, 16, obs_dim=2, act_dim=2, seed=0)
    rows = _online_rows(2, value=2.0)
    rows["fail_onset"][:] = 1.0
    online.insert(rows)
    offline = replay.OfflineSampler(_offline_data(8, value=1.0), seed=0)
    batch = replay.mixed_sample(
        offline,
        online,
        num_rows=4,
        reward_shift=-1.0,
        shaping_coefs=torch.tensor([0.0, 5.0]),
        device=torch.device("cpu"),
    )
    rewards = batch["rewards"]
    # Agent 0: offline rows 1 - 1 = 0, online rows 2 - 1 = 1.
    assert torch.all(rewards[0, 0::2] == 0.0)
    assert torch.all(rewards[0, 1::2] == 1.0)
    # Agent 1 also subtracts 5 on online rows, whose fail_onset is 1.
    assert torch.all(rewards[1, 0::2] == 0.0)
    assert torch.all(rewards[1, 1::2] == -4.0)
    resampled = online.sample(4)
    assert np.all(resampled["rewards"] == 2.0)


def test_set_labels_and_ring_wraparound():
    """Labels write into the right slots and the ring reuses slots."""
    online = replay.OnlineReplay(1, 4, obs_dim=2, act_dim=2, seed=0)
    slots = []
    for step in range(6):
        slot = online.insert(_online_rows(1, value=float(step)))
        slots.append(int(slot[0]))
    assert slots == [0, 1, 2, 3, 0, 1]
    assert len(online) == 4
    online.set_labels(
        agent=0,
        slots=np.array([2, 3]),
        labels=np.array([1.0, 0.0], dtype=np.float32),
        valid=np.array([1.0, 1.0], dtype=np.float32),
    )
    sampled = online.sample(64)
    labeled = sampled["label_valid"][0] == 1.0
    assert labeled.any()
    assert set(np.unique(sampled["fail_labels"][0][labeled])) <= {0.0, 1.0}


def test_per_agent_sampling_streams_differ():
    """Two agents draw different indices from their own streams."""
    online = replay.OnlineReplay(2, 8, obs_dim=2, act_dim=2, seed=0)
    for step in range(8):
        online.insert(_online_rows(2, value=float(step)))
    sampled = online.sample(32)
    assert not np.array_equal(
        sampled["observations"][0], sampled["observations"][1]
    )
