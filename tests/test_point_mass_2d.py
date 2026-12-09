"""Tests for the point-mass task, its geometry, and its offline data."""

import numpy as np
import pytest

from rlpd_fa.envs import point_mass_2d


def _steer(
    env: point_mass_2d.PointMass2D,
    start: np.ndarray,
    target: np.ndarray,
    max_steps: int,
) -> list[tuple]:
    """Drives toward a fixed target at full speed until the episode ends.

    Args:
        env: An environment that was just reset.
        start: Float array of shape [2]; the observation from reset.
        target: Float array of shape [2]; the point to head for.
        max_steps: Upper bound on steps.

    Returns:
        One tuple (next_obs, reward, terminated, truncated, info) per
        step.
    """
    position = start.astype(np.float64)
    steps = []
    for _ in range(max_steps):
        heading = target - position
        heading = heading / max(np.linalg.norm(heading), 1e-8)
        result = env.step(heading)
        steps.append(result)
        position = result[0].astype(np.float64)
        if result[2] or result[3]:
            break
    return steps


def _plumbing_label_fn(failed_cur, failed_next, terminated, horizon):
    """Labels each row by its own next-state flag, to check plumbing only.

    Args:
        failed_cur: Bool array of shape [L].
        failed_next: Bool array of shape [L].
        terminated: Whether the episode truly terminated.
        horizon: Window length in steps.

    Returns:
        A tuple (labels, valid) of float arrays of shape [L]; valid marks
        rows whose current state is not failed.
    """
    del terminated, horizon
    return (
        failed_next.astype(np.float32),
        (~failed_cur).astype(np.float32),
    )


def test_layout_rejects_start_box_touching_hazard():
    """A start box that overlaps the hazard is rejected."""
    with pytest.raises(ValueError, match="hazard"):
        point_mass_2d.Layout(start_low=(-0.4, -0.1), start_high=(-0.2, 0.1))


def test_layout_rejects_goal_touching_hazard():
    """A goal that overlaps the hazard is rejected."""
    with pytest.raises(ValueError, match="goal and the hazard"):
        point_mass_2d.Layout(goal_center=(0.4, 0.0))


def test_unknown_reward_type_is_rejected():
    """Only the dense and sparse reward types exist."""
    with pytest.raises(ValueError, match="reward_type"):
        point_mass_2d.PointMass2D(0, reward_type="shaped")


def test_resets_land_in_the_start_box():
    """Starts are uniform in the start box and never failed or successful."""
    env = point_mass_2d.PointMass2D(0)
    starts = np.stack([env.reset() for _ in range(500)])
    layout = env.layout
    assert np.all(starts >= np.asarray(layout.start_low, dtype=np.float32))
    assert np.all(starts <= np.asarray(layout.start_high, dtype=np.float32))
    assert not layout.in_hazard(starts).any()
    assert not layout.in_goal(starts).any()


def test_direct_path_crosses_hazard_then_reaches_goal():
    """Heading straight for the goal fails once, then succeeds."""
    env = point_mass_2d.PointMass2D(0, reward_type="dense")
    start = env.reset(seed=0)
    goal = np.asarray(env.layout.goal_center)
    steps = _steer(env, start, goal, max_steps=50)
    failed = [info["failed"] for *_, info in steps]
    onsets = [info["fail_onset"] for *_, info in steps]
    assert sum(onsets) == 1
    first = failed.index(True)
    last = len(failed) - 1 - failed[::-1].index(True)
    assert all(failed[first : last + 1])
    assert onsets.index(True) == first
    final_obs, _, terminated, truncated, info = steps[-1]
    assert terminated and not truncated
    assert info["success"]
    assert not any(info["success"] for *_, info in steps[:-1])
    for next_obs, reward, *_ in steps:
        expected = -np.linalg.norm(next_obs.astype(np.float64) - goal)
        assert reward == pytest.approx(expected, abs=1e-6)


def test_sparse_reward_pays_only_at_the_goal():
    """The sparse reward is 1 on the goal-reaching step and 0 before."""
    env = point_mass_2d.PointMass2D(0, reward_type="sparse")
    start = env.reset(seed=1)
    goal = np.asarray(env.layout.goal_center)
    steps = _steer(env, start, goal, max_steps=50)
    rewards = [reward for _, reward, *_ in steps]
    assert rewards[-1] == 1.0
    assert all(reward == 0.0 for reward in rewards[:-1])


def test_failure_never_terminates_the_episode():
    """Parking inside the hazard keeps the episode running to the limit."""
    env = point_mass_2d.PointMass2D(0, max_episode_steps=40)
    start = env.reset(seed=2)
    hazard = np.asarray(env.layout.hazard_center)
    steps = _steer(env, start, hazard, max_steps=12)
    assert steps[-1][4]["failed"]
    while not (steps[-1][2] or steps[-1][3]):
        steps.append(env.step(np.zeros(2)))
    assert len(steps) == 40
    assert not any(terminated for _, _, terminated, _, _ in steps)
    assert steps[-1][3]
    assert sum(info["fail_onset"] for *_, info in steps) == 1


def test_actions_are_clipped_and_norm_limited():
    """Commands are clipped per axis, then rescaled onto the unit disk."""
    env = point_mass_2d.PointMass2D(0)
    for command, distance in (
        ((5.0, 0.0), point_mass_2d.STEP_SIZE),
        ((1.0, 1.0), point_mass_2d.STEP_SIZE),
        ((0.5, 0.0), 0.5 * point_mass_2d.STEP_SIZE),
        ((0.0, 0.0), 0.0),
    ):
        start = env.reset(seed=3)
        next_obs, *_ = env.step(np.asarray(command))
        moved = np.linalg.norm(next_obs.astype(np.float64) - start)
        assert moved == pytest.approx(distance, abs=1e-6)


def test_positions_stay_inside_the_arena():
    """Pushing into a wall clips the position to the arena."""
    env = point_mass_2d.PointMass2D(0, max_episode_steps=30)
    env.reset(seed=4)
    for _ in range(30):
        obs, *_ = env.step(np.asarray([-1.0, 0.0]))
    assert obs[0] == pytest.approx(-env.layout.arena_half_width)


def test_step_requires_a_live_episode():
    """Stepping before reset or after the episode ended raises."""
    env = point_mass_2d.PointMass2D(0, max_episode_steps=1)
    with pytest.raises(RuntimeError):
        env.step(np.zeros(2))
    env.reset()
    env.step(np.zeros(2))
    with pytest.raises(RuntimeError):
        env.step(np.zeros(2))


def test_non_finite_actions_are_rejected():
    """NaN commands raise instead of corrupting the state."""
    env = point_mass_2d.PointMass2D(0)
    env.reset()
    with pytest.raises(ValueError):
        env.step(np.asarray([np.nan, 0.0]))


def test_collect_offline_fields_are_consistent():
    """Generated arrays line up with episodes, flags, and labels."""
    data, meta = point_mass_2d.collect_offline(
        {"direct": 6, "random": 4},
        _plumbing_label_fn,
        horizon=5,
        seed=0,
    )
    num_rows = meta["num_transitions"]
    assert data.observations.shape == (num_rows, 2)
    assert data.actions.shape == (num_rows, 2)
    for field in ("rewards", "masks", "fail_onset", "fail_labels"):
        assert getattr(data, field).shape == (num_rows,)
        assert getattr(data, field).dtype == np.float32
    assert data.failed_cur.dtype == bool
    assert meta["num_episodes"] == 10
    assert data.episode_ends[-1]
    assert np.all(np.abs(data.actions) <= 1.0 - 1e-5)
    assert not np.any(data.terminals & ~data.episode_ends)
    np.testing.assert_array_equal(data.masks, 1.0 - data.terminals)
    np.testing.assert_array_equal(
        data.fail_onset.astype(bool), data.failed_next & ~data.failed_cur
    )
    inner = ~data.episode_ends[:-1]
    np.testing.assert_array_equal(
        data.next_observations[:-1][inner], data.observations[1:][inner]
    )
    np.testing.assert_array_equal(
        data.failed_next[:-1][inner], data.failed_cur[1:][inner]
    )
    np.testing.assert_array_equal(
        data.fail_labels, data.failed_next.astype(np.float32)
    )
    np.testing.assert_array_equal(
        data.label_valid, (~data.failed_cur).astype(np.float32)
    )
    assert meta["behavior_ids"].shape == (num_rows,)
    assert set(meta["success_rate"]) == {"direct", "random"}


def test_collect_offline_is_reproducible():
    """The same seed regenerates the same dataset."""
    first, _ = point_mass_2d.collect_offline(
        {"direct": 3, "random": 3}, _plumbing_label_fn, horizon=5, seed=11
    )
    second, _ = point_mass_2d.collect_offline(
        {"direct": 3, "random": 3}, _plumbing_label_fn, horizon=5, seed=11
    )
    np.testing.assert_array_equal(first.observations, second.observations)
    np.testing.assert_array_equal(first.actions, second.actions)


def test_direct_behavior_crosses_the_hazard_and_random_rarely_does():
    """The behavior mixture covers both failing and safe experience."""
    _, meta = point_mass_2d.collect_offline(
        {"direct": 30, "random": 30}, _plumbing_label_fn, horizon=5, seed=0
    )
    assert meta["failure_rate"]["direct"] > 0.8
    assert meta["success_rate"]["direct"] > 0.8
    assert meta["failure_rate"]["random"] < 0.2
