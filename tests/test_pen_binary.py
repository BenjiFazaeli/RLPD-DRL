"""Tests for the pen-binary task: predicate, adapter, and AWAC loader.

The simulator tests need the mj_envs fork installed by
``scripts/setup_env.sh`` and skip cleanly without it. The loader tests
run on synthetic demonstration files written in the stored AWAC format,
so they need neither the simulator nor the real data; one final test
exercises the real files and skips when they are absent.
"""

import math
import os

import numpy as np
import pytest

from rlpd_fa.data import offline
from rlpd_fa.envs import failure_events

_TASK = "pen-binary-v0"
_OBS_DIM = 45
# The pen body height sits 19 entries before the observation end, which
# is index 26 of the 45-dimensional pen observation.
_HEIGHT = _OBS_DIM - 19
_ACT_DIM = 4
_HELD = 0.2
_DROPPED = 0.05
# Sentinel for the extra trailing reward entry the loader must trim.
_EXTRA_REWARD = 99.0


def test_pen_drop_predicate_logic():
    """The predicate fires exactly below the task's drop height."""
    held = np.zeros(_OBS_DIM, dtype=np.float32)
    held[_HEIGHT] = _HELD
    dropped = np.zeros(_OBS_DIM, dtype=np.float32)
    dropped[_HEIGHT] = _DROPPED
    assert not failure_events.pen_dropped(held)
    assert failure_events.pen_dropped(dropped)
    both = np.stack([held, dropped])
    assert failure_events.pen_dropped(both).tolist() == [False, True]


def test_pen_drop_threshold_is_strict():
    """Exactly at the threshold the pen does not count as dropped.

    The environment's own reward code penalizes ``obj_pos[2] < 0.075``,
    a strict inequality, so the predicate mirrors it.
    """
    at_threshold = np.zeros(_OBS_DIM, dtype=np.float32)
    at_threshold[_HEIGHT] = failure_events.PEN_DROP_HEIGHT
    assert not failure_events.pen_dropped(at_threshold)


def test_failed_state_fn_dispatches_pen_tasks():
    """Tasks starting with pen get the drop predicate."""
    assert failure_events.failed_state_fn(_TASK) is failure_events.pen_dropped


def _expert_trajectory(
    rng: np.random.Generator, length: int, heights: np.ndarray, terminal: bool
) -> dict:
    """Builds one trajectory in the stored expert demonstration format.

    Args:
        rng: Random source for observations and actions.
        length: Number of transitions.
        heights: Float array of shape [length + 1]; the pen height along
            the observation chain.
        terminal: Mark the last transition terminal in the stored data.

    Returns:
        A dict shaped like one entry of ``{pen}2_sparse.npy``: dict
        observations and next_observations per step, stacked actions,
        a reward array with one extra trailing entry, and terminals.
    """
    chain = rng.uniform(0.2, 1.0, (length + 1, _OBS_DIM)).astype(np.float32)
    chain[:, _HEIGHT] = heights
    rewards = np.arange(length + 1, dtype=np.float32)
    rewards[-1] = _EXTRA_REWARD
    terminals = np.zeros(length, dtype=np.float32)
    if terminal:
        terminals[-1] = 1.0
    return {
        "observations": [
            {"state_observation": chain[t]} for t in range(length)
        ],
        "next_observations": [
            {"state_observation": chain[t + 1]} for t in range(length)
        ],
        "actions": [
            rng.uniform(-2.0, 2.0, _ACT_DIM).astype(np.float32)
            for _ in range(length)
        ],
        "rewards": rewards,
        "terminals": terminals,
    }


def _bc_trajectory(rng: np.random.Generator, length: int) -> dict:
    """Builds one trajectory in the stored BC demonstration format.

    Args:
        rng: Random source for observations and actions.
        length: Number of transitions.

    Returns:
        A dict of arrays shaped like one entry of
        ``{pen}_bc_sparse4.npy``, including an env_infos key the loader
        must drop.
    """
    chain = rng.uniform(0.2, 1.0, (length + 1, _OBS_DIM)).astype(np.float32)
    chain[:, _HEIGHT] = _HELD
    return {
        "observations": chain[:-1],
        "next_observations": chain[1:],
        "actions": rng.uniform(-2.0, 2.0, (length, _ACT_DIM)).astype(
            np.float32
        ),
        "rewards": np.zeros(length, dtype=np.float32),
        "terminals": np.zeros(length, dtype=np.float32),
        "env_infos": [{"ignored": True}] * length,
    }


_EXPERT_COUNT = 10
_EXPERT_LEN = 5
_BC_COUNT = 10
_BC_LEN = 3
# The reference keeps the first 90 percent of trajectories per file.
_EXPERT_USED = 9
_BC_USED = 9


@pytest.fixture()
def awac_dir(tmp_path, monkeypatch):
    """Synthetic AWAC files in a temporary data directory.

    Expert trajectory 0 drops the pen after its second transition; every
    other trajectory keeps it held. Expert trajectory 1 is stored with a
    terminal last transition, which the loader must remove.
    """
    data_dir = tmp_path / "data"
    directory = data_dir / "awac-data"
    directory.mkdir(parents=True)
    monkeypatch.setenv("RLPD_DATA_DIR", str(data_dir))

    rng = np.random.default_rng(0)
    held = np.full(_EXPERT_LEN + 1, _HELD, dtype=np.float32)
    drop = held.copy()
    drop[3:] = _DROPPED
    expert = [
        _expert_trajectory(
            rng,
            _EXPERT_LEN,
            drop if i == 0 else held,
            terminal=(i == 1),
        )
        for i in range(_EXPERT_COUNT)
    ]
    bc = [_bc_trajectory(rng, _BC_LEN) for _ in range(_BC_COUNT)]
    np.save(
        directory / "pen2_sparse.npy",
        np.array(expert, dtype=object),
        allow_pickle=True,
    )
    np.save(
        directory / "pen_bc_sparse4.npy",
        np.array(bc, dtype=object),
        allow_pickle=True,
    )
    return directory


def test_binary_loader_splits_and_trims(awac_dir):
    """The loader keeps 90 percent of trajectories and trims rewards."""
    data = offline.load_offline(_TASK)
    rows = _EXPERT_USED * _EXPERT_LEN + _BC_USED * _BC_LEN
    assert data.observations.shape == (rows, _OBS_DIM)
    assert data.actions.shape == (rows, _ACT_DIM)
    # The extra trailing reward entry of each trajectory never loads.
    assert not np.any(data.rewards == _EXTRA_REWARD)
    expert_rewards = data.rewards[: _EXPERT_USED * _EXPERT_LEN]
    assert np.allclose(
        expert_rewards.reshape(_EXPERT_USED, _EXPERT_LEN),
        np.arange(_EXPERT_LEN, dtype=np.float32),
    )


def test_binary_loader_removes_terminals_and_clips(awac_dir):
    """Terminal removal makes every mask 1; actions are clipped."""
    data = offline.load_offline(_TASK)
    assert not data.terminals.any()
    assert np.all(data.masks == 1.0)
    limit = 1.0 - 1e-5
    assert data.actions.max() <= limit
    assert data.actions.min() >= -limit


def test_binary_loader_detects_episode_boundaries(awac_dir):
    """Episodes end exactly at trajectory boundaries."""
    data = offline.load_offline(_TASK)
    expert_rows = _EXPERT_USED * _EXPERT_LEN
    expected = [
        i * _EXPERT_LEN + _EXPERT_LEN - 1 for i in range(_EXPERT_USED)
    ] + [expert_rows + i * _BC_LEN + _BC_LEN - 1 for i in range(_BC_USED)]
    assert np.flatnonzero(data.episode_ends).tolist() == expected


def test_binary_loader_annotates_failures(awac_dir):
    """Failure flags follow the drop predicate over the stored states."""
    data = offline.load_offline(_TASK)
    # Trajectory 0 drops the pen on its third transition (states 3 and
    # later are below the threshold), so the onset is at row 2.
    assert data.failed_cur[:_EXPERT_LEN].tolist() == [
        False,
        False,
        False,
        True,
        True,
    ]
    assert data.failed_next[:_EXPERT_LEN].tolist() == [
        False,
        False,
        True,
        True,
        True,
    ]
    assert data.fail_onset[:_EXPERT_LEN].tolist() == [0, 0, 1, 0, 0]
    assert not data.fail_onset[_EXPERT_LEN:].any()
    # Without a label function, nothing is marked trainable.
    assert not data.label_valid.any()


def test_binary_loader_without_bc_data(awac_dir):
    """Excluding BC data keeps only the expert transitions."""
    (awac_dir / "pen_bc_sparse4.npy").unlink()
    data = offline.load_offline(_TASK, include_bc_data=False)
    assert len(data.rewards) == _EXPERT_USED * _EXPERT_LEN


def test_binary_loader_label_fn_is_applied(awac_dir):
    """A provided label function fills labels and validity."""

    def fake_labels(failed_cur, failed_next, ends, terminals, horizon):
        """Marks every row valid with a zero label."""
        size = len(failed_cur)
        return (
            np.zeros(size, dtype=np.float32),
            np.ones(size, dtype=np.float32),
        )

    data = offline.load_offline(_TASK, label_fn=fake_labels, horizon=10)
    assert data.label_valid.all()


def test_binary_loader_missing_file_message(tmp_path, monkeypatch):
    """A missing demonstration file raises and names the expected path."""
    monkeypatch.setenv("RLPD_DATA_DIR", str(tmp_path))
    expected = os.path.join(str(tmp_path), "awac-data", "pen2_sparse.npy")
    with pytest.raises(FileNotFoundError, match="pen2_sparse.npy"):
        offline.load_offline(_TASK)
    try:
        offline.load_offline(_TASK)
    except FileNotFoundError as error:
        assert expected in str(error)


def test_binary_loader_unset_data_dir(monkeypatch):
    """An unset data directory raises with setup instructions."""
    monkeypatch.delenv("RLPD_DATA_DIR", raising=False)
    with pytest.raises(FileNotFoundError, match="RLPD_DATA_DIR"):
        offline.load_offline(_TASK)


@pytest.fixture(scope="module")
def pen_adapter():
    """One shared pen adapter; skips where mj_envs is not installed."""
    pytest.importorskip("mj_envs")
    from rlpd_fa.envs import d4rl_env

    return d4rl_env.make_env(_TASK, seed=0)


def test_pen_height_sits_at_obs_minus_19(pen_adapter):
    """obs[-19] equals the simulator's pen body height."""
    obs = pen_adapter.reset(seed=0)
    assert obs.shape == (_OBS_DIM,)
    unwrapped = pen_adapter.unwrapped
    obj_pos = unwrapped.data.body_xpos[unwrapped.obj_bid].ravel()
    assert np.allclose(obs[-21:-18], obj_pos, atol=1e-6)
    assert np.isclose(obs[-19], obj_pos[2], atol=1e-6)


def test_pen_rollout_flags_match_simulator(pen_adapter):
    """Step info carries the protocol flags and tracks the simulator."""
    pen_adapter.reset(seed=0)
    rng = np.random.default_rng(1)
    for _ in range(25):
        obs, reward, terminated, truncated, info = pen_adapter.step(
            rng.uniform(-1, 1, pen_adapter.action_dim)
        )
        for key in ("success", "failed", "fail_onset"):
            assert key in info
        unwrapped = pen_adapter.unwrapped
        height = float(unwrapped.data.body_xpos[unwrapped.obj_bid][2])
        assert info["failed"] == (height < failure_events.PEN_DROP_HEIGHT)
        assert info["success"] == bool(info["goal_achieved"])
        if terminated or truncated:
            pen_adapter.reset()


def test_pen_normalized_score_is_nan(pen_adapter):
    """pen-binary-v0 has no D4RL reference score."""
    assert math.isnan(pen_adapter.normalized_score(0.0))


def test_real_awac_dataset_when_present():
    """The real demonstration files load with consistent annotations.

    Skips unless the AWAC files sit in ``$RLPD_DATA_DIR/awac-data``; the
    reference README's Google Drive link for them currently returns 404,
    so this test documents the check that runs once the files arrive.
    """
    data_dir = os.environ.get("RLPD_DATA_DIR", "")
    path = os.path.join(data_dir, "awac-data", "pen2_sparse.npy")
    if not data_dir or not os.path.isfile(path):
        pytest.skip("AWAC demonstration files are not available")
    data = offline.load_offline(_TASK)
    assert data.observations.shape[1] == _OBS_DIM
    assert np.all(data.masks == 1.0)
    assert data.episode_ends[-1]
    onset = data.fail_onset.astype(bool)
    assert np.all(~data.failed_cur[onset])
    assert np.all(data.failed_next[onset])
