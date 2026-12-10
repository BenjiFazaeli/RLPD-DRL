"""Tests for the D4RL adapter and offline loader.

These tests need the d4rl extra and the simulator setup from
``scripts/setup_env.sh``; they skip cleanly where the stack is absent.
"""

import numpy as np
import pytest

# importorskip only catches ImportError, but without the GL setup from
# scripts/setup_env.sh importing d4rl dies compiling mujoco-py bindings,
# so any failure to import skips the module.
try:
    import d4rl  # noqa: F401
except Exception as exc:
    pytest.skip(f"d4rl stack unavailable: {exc}", allow_module_level=True)

from rlpd_fa.data import offline  # noqa: E402
from rlpd_fa.envs import d4rl_env, failure_events  # noqa: E402

_TASK = "antmaze-umaze-v2"


@pytest.fixture(scope="module")
def adapter() -> d4rl_env.D4RLEnvAdapter:
    """One shared adapter, since environment creation is slow."""
    return d4rl_env.make_env(_TASK, seed=0)


def test_seeded_rollout_populates_failure_flags(adapter):
    """A seeded rollout exposes the protocol info and float32 arrays."""
    obs = adapter.reset(seed=0)
    assert obs.dtype == np.float32
    assert obs.shape == (adapter.observation_dim,)
    for _ in range(20):
        action = np.random.default_rng(1).uniform(-1, 1, adapter.action_dim)
        obs, reward, terminated, truncated, info = adapter.step(action)
        assert obs.dtype == np.float32
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        for key in ("success", "failed", "fail_onset"):
            assert key in info
        if terminated or truncated:
            adapter.reset()


def test_seeding_known_limitation(adapter):
    """Exact reset reproduction is not supported by the d4rl mazes.

    The maze reset path draws from state that none of env.seed, the
    global numpy generator, or the python random module control, so the
    adapter documents this limitation instead of promising exact
    resets. Seeded spaces stay reproducible, which this test pins down.
    """
    adapter.reset(seed=7)
    space = adapter.unwrapped.action_space
    space.seed(11)
    first = space.sample()
    space.seed(11)
    second = space.sample()
    assert np.allclose(first, second)


def test_quaternion_sits_at_obs_3_to_7(adapter):
    """obs[3:7] equals qpos[3:7], the assumption of the predicate."""
    obs = adapter.reset(seed=3)
    qpos = adapter.unwrapped.sim.data.qpos
    assert np.allclose(obs[3:7], qpos[3:7], atol=1e-6)


def test_flip_predicate_logic():
    """The predicate fires exactly on flipped quaternions."""
    upright = np.zeros(29, dtype=np.float32)
    upright[3:7] = (1.0, 0.0, 0.0, 0.0)
    flipped = np.zeros(29, dtype=np.float32)
    flipped[3:7] = (0.0, 1.0, 0.0, 0.0)
    assert not failure_events.antmaze_flipped(upright)
    assert failure_events.antmaze_flipped(flipped)
    both = np.stack([upright, flipped])
    assert failure_events.antmaze_flipped(both).tolist() == [False, True]


def test_offline_loader_annotations():
    """The loader clips actions and builds consistent annotations."""
    data = offline.load_offline(_TASK)
    num_rows = len(data.rewards)
    assert num_rows > 100_000
    limit = 1.0 - 1e-5
    assert data.actions.max() <= limit
    assert data.actions.min() >= -limit
    assert data.episode_ends[-1]
    assert data.masks.dtype == np.float32
    assert set(np.unique(data.terminals)) <= {False, True}
    # Terminal rows end episodes, and masks mirror terminals.
    assert np.all(data.episode_ends[data.terminals])
    assert np.allclose(data.masks, 1.0 - data.terminals)
    # Onset only where the next state is failed and the current is not.
    onset = data.fail_onset.astype(bool)
    assert np.all(~data.failed_cur[onset])
    assert np.all(data.failed_next[onset])
    # Without a label function, nothing is marked trainable.
    assert not data.label_valid.any()
    base_rate = float(data.failed_next.mean())
    print(f"failed_next base rate {base_rate:.5f}")
    assert 0.0 <= base_rate < 1.0


def test_label_fn_is_applied():
    """A provided label function fills labels and validity."""

    def fake_labels(failed_cur, failed_next, ends, terminals, horizon):
        size = len(failed_cur)
        return (
            np.zeros(size, dtype=np.float32),
            np.ones(size, dtype=np.float32),
        )

    data = offline.load_offline(_TASK, label_fn=fake_labels, horizon=5)
    assert data.label_valid.all()
