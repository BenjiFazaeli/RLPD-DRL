"""Conformance tests shared by every EnvAdapter implementation.

Each adapter registers a factory in ``_FACTORIES`` that maps a seed to a
fresh adapter. A benchmark adapter whose simulator is not installed
should call ``pytest.importorskip`` inside its factory so the suite
skips it instead of failing.
"""

from collections.abc import Callable

import numpy as np
import pytest

from rlpd_fa import types
from rlpd_fa.envs import point_mass_2d

_FACTORIES: dict[str, Callable[[int], types.EnvAdapter]] = {
    "point_mass_2d_dense": lambda seed: point_mass_2d.PointMass2D(
        seed, reward_type="dense"
    ),
    "point_mass_2d_sparse": lambda seed: point_mass_2d.PointMass2D(
        seed, reward_type="sparse"
    ),
}

_INFO_KEYS = ("success", "failed", "fail_onset")


def _rollout(
    env: types.EnvAdapter, seed: int, num_steps: int, action_seed: int
) -> list[tuple]:
    """Steps an adapter with uniform random actions, resetting as needed.

    Args:
        env: The adapter under test.
        seed: Seed for the first reset.
        num_steps: Total steps across episodes.
        action_seed: Seed for the action stream.

    Returns:
        One tuple (obs, action, next_obs, reward, terminated, truncated,
        info) per step.
    """
    rng = np.random.default_rng(action_seed)
    obs = env.reset(seed=seed)
    act_dim = getattr(env, "action_dim", 2)
    steps = []
    for _ in range(num_steps):
        action = rng.uniform(-1.0, 1.0, act_dim).astype(np.float32)
        next_obs, reward, terminated, truncated, info = env.step(action)
        steps.append(
            (obs, action, next_obs, reward, terminated, truncated, info)
        )
        obs = env.reset() if terminated or truncated else next_obs
    return steps


@pytest.mark.parametrize("name", sorted(_FACTORIES))
def test_reset_returns_float32_vector(name):
    """A reset returns a finite single-precision observation vector."""
    obs = _FACTORIES[name](0).reset(seed=0)
    assert isinstance(obs, np.ndarray)
    assert obs.ndim == 1
    assert obs.dtype == np.float32
    assert np.all(np.isfinite(obs))


@pytest.mark.parametrize("name", sorted(_FACTORIES))
def test_step_returns_protocol_tuple(name):
    """A step returns typed values and the three failure info bools."""
    env = _FACTORIES[name](0)
    first = env.reset(seed=0)
    for obs, _, next_obs, reward, terminated, truncated, info in _rollout(
        env, seed=0, num_steps=200, action_seed=1
    ):
        assert next_obs.shape == first.shape
        assert next_obs.dtype == np.float32
        assert obs.shape == first.shape
        assert isinstance(reward, float | np.floating)
        assert np.isfinite(reward)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        for key in _INFO_KEYS:
            assert isinstance(info[key], bool), key


@pytest.mark.parametrize("name", sorted(_FACTORIES))
def test_seeded_reset_is_reproducible(name):
    """The same reset seed gives the same start regardless of history."""
    env_a = _FACTORIES[name](0)
    env_b = _FACTORIES[name](123)
    env_b.reset()
    np.testing.assert_array_equal(env_a.reset(seed=7), env_b.reset(seed=7))
    np.testing.assert_array_equal(env_a.reset(seed=7), env_a.reset(seed=7))


@pytest.mark.parametrize("name", sorted(_FACTORIES))
def test_seeded_rollouts_are_reproducible(name):
    """Equal seeds and actions give identical trajectories."""
    first = _rollout(_FACTORIES[name](0), seed=3, num_steps=150, action_seed=4)
    second = _rollout(_FACTORIES[name](9), seed=3, num_steps=150, action_seed=4)
    for step_a, step_b in zip(first, second, strict=True):
        np.testing.assert_array_equal(step_a[2], step_b[2])
        assert step_a[3:] == step_b[3:]


@pytest.mark.parametrize("name", sorted(_FACTORIES))
def test_fail_onset_marks_entry_into_failure(name):
    """fail_onset is set exactly when a non-failed state becomes failed."""
    env = _FACTORIES[name](0)
    previously_failed = False
    for *_, terminated, truncated, info in _rollout(
        env, seed=5, num_steps=500, action_seed=6
    ):
        assert info["fail_onset"] == (info["failed"] and not previously_failed)
        # Reset states are not failed, which the training loop relies on.
        previously_failed = info["failed"] and not (terminated or truncated)
