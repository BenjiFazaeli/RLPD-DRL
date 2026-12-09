"""A 2D point-mass toy task with a hazard region, for teaching and checks.

A small environment with analytically known failure states, used by the
educational notebook to illustrate labels, the predictor, and the actor
penalty without MuJoCo. It implements the EnvAdapter protocol of
``rlpd_fa/types.py`` and ships a scripted behavior mixture that generates
an offline dataset with known composition.

The point mass starts in a box on the left of a square arena, and
reaching the goal disk on the right is success and true termination.
A hazard disk sits on the straight line between them. Being inside the
hazard is the failure predicate: it changes neither the dynamics nor the
reward and never ends the episode, so a pure return maximizer has no
reason to avoid it. That isolates the effect of the failure-aware
penalty, whose only source of information is the failure flag.
"""

import dataclasses
from collections.abc import Callable

import numpy as np

from rlpd_fa import types

# Largest displacement per step. Velocity commands are rescaled onto
# the unit disk, so moving diagonally is no faster than moving along an
# axis and a detour around the hazard costs real time.
STEP_SIZE = 0.1

# Offline action clipping bound shared with the reference loaders (see
# ``rlpd_fa.types.OfflineData``).
_ACTION_LIMIT = 1.0 - 1e-5

REWARD_TYPES = ("dense", "sparse")
BEHAVIORS = ("direct", "random")

LabelFn = Callable[
    [np.ndarray, np.ndarray, bool, int], tuple[np.ndarray, np.ndarray]
]


@dataclasses.dataclass(frozen=True)
class Layout:
    """Geometry of the arena, the start box, the goal, and the hazard.

    Attributes:
        arena_half_width: Positions are clipped to
            [-arena_half_width, arena_half_width] on both axes.
        start_low: Lower corner (x, y) of the uniform start box.
        start_high: Upper corner (x, y) of the uniform start box.
        goal_center: Center (x, y) of the goal disk.
        goal_radius: Radius of the goal disk.
        hazard_center: Center (x, y) of the hazard disk.
        hazard_radius: Radius of the hazard disk.
    """

    arena_half_width: float = 1.0
    start_low: tuple[float, float] = (-0.9, -0.25)
    start_high: tuple[float, float] = (-0.7, 0.25)
    goal_center: tuple[float, float] = (0.75, 0.0)
    goal_radius: float = 0.15
    hazard_center: tuple[float, float] = (0.0, 0.0)
    hazard_radius: float = 0.3

    def __post_init__(self) -> None:
        """Validates the geometry.

        Raises:
            ValueError: If the start box is empty, leaves the arena, or
                touches the goal or the hazard, or if the goal touches the
                hazard.
        """
        low = np.asarray(self.start_low, dtype=np.float64)
        high = np.asarray(self.start_high, dtype=np.float64)
        if np.any(low > high):
            raise ValueError("start_low must not exceed start_high.")
        if np.any(np.abs(np.concatenate([low, high])) > self.arena_half_width):
            raise ValueError("The start box must lie inside the arena.")
        # Reset states must never be failed or successful, because the
        # training loop assumes a fresh episode starts outside both.
        for name, center, radius in (
            ("goal", self.goal_center, self.goal_radius),
            ("hazard", self.hazard_center, self.hazard_radius),
        ):
            nearest = np.clip(np.asarray(center), low, high)
            if np.linalg.norm(nearest - np.asarray(center)) <= radius:
                raise ValueError(f"The start box touches the {name}.")
        gap = np.linalg.norm(
            np.asarray(self.goal_center) - np.asarray(self.hazard_center)
        )
        if gap <= self.goal_radius + self.hazard_radius:
            raise ValueError("The goal and the hazard must not touch.")

    def in_hazard(self, positions: np.ndarray) -> np.ndarray:
        """Evaluates the failure predicate.

        Args:
            positions: Float array of shape [..., 2].

        Returns:
            Bool array of shape [...]; True strictly inside the hazard.
        """
        offset = np.asarray(positions) - np.asarray(self.hazard_center)
        return np.linalg.norm(offset, axis=-1) < self.hazard_radius

    def in_goal(self, positions: np.ndarray) -> np.ndarray:
        """Evaluates the success predicate.

        Args:
            positions: Float array of shape [..., 2].

        Returns:
            Bool array of shape [...]; True inside the goal or on its
            boundary.
        """
        offset = np.asarray(positions) - np.asarray(self.goal_center)
        return np.linalg.norm(offset, axis=-1) <= self.goal_radius


class PointMass2D:
    """EnvAdapter for a velocity-controlled point mass with a hazard.

    The agent steers a point mass toward a goal; entering the hazard
    region is the failure event, and reaching the goal is success and
    true termination. Failure never terminates the episode. The
    observation is the position (x, y), so states can be plotted
    directly.

    Rewards are dense (minus the distance from the next position to the
    goal center, every step) or sparse (1 on reaching the goal, else 0).

    Attributes:
        layout: The task geometry.
        reward_type: Either "dense" or "sparse".
        max_episode_steps: Steps after which an episode is truncated.
        observation_dim: Observation size, 2.
        action_dim: Action size, 2.
    """

    observation_dim = 2
    action_dim = 2

    def __init__(
        self,
        seed: int,
        reward_type: str = "dense",
        max_episode_steps: int = 50,
        layout: Layout | None = None,
    ):
        """Creates the task.

        Args:
            seed: Seed for the initial-state stream.
            reward_type: Either "dense" or "sparse".
            max_episode_steps: Time limit in steps; reaching it truncates
                the episode.
            layout: Task geometry; None uses the default ``Layout()``.

        Raises:
            ValueError: If reward_type is unknown or max_episode_steps is
                not positive.
        """
        if reward_type not in REWARD_TYPES:
            raise ValueError(
                f"reward_type must be one of {REWARD_TYPES}, "
                f"got {reward_type!r}."
            )
        if max_episode_steps < 1:
            raise ValueError("max_episode_steps must be positive.")
        self.layout = layout if layout is not None else Layout()
        self.reward_type = reward_type
        self.max_episode_steps = max_episode_steps
        self._rng = np.random.default_rng(seed)
        self._position: np.ndarray | None = None
        self._steps = 0
        self._episode_over = True

    def reset(self, seed: int | None = None) -> np.ndarray:
        """Resets the point mass to a random start.

        Args:
            seed: Optional seed applied before resetting.

        Returns:
            The initial observation, a float array of shape [obs_dim].
        """
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._position = self._rng.uniform(
            self.layout.start_low, self.layout.start_high
        )
        self._steps = 0
        self._episode_over = False
        return self._position.astype(np.float32)

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Advances the point mass by one velocity command.

        The command is clipped to [-1, 1] per axis, rescaled onto the
        unit disk if its norm exceeds 1, and multiplied by
        ``STEP_SIZE``; the new position is clipped to the arena.

        Args:
            action: Float array of shape [2], in [-1, 1].

        Returns:
            A tuple (obs, reward, terminated, truncated, info) with the
            failure bools required by the EnvAdapter protocol.

        Raises:
            RuntimeError: If called before ``reset`` or after the
                episode ended.
            ValueError: If the action is not a finite 2-vector.
        """
        if self._episode_over or self._position is None:
            raise RuntimeError("Call reset() before stepping a new episode.")
        command = np.asarray(action, dtype=np.float64).reshape(-1)
        if command.shape != (2,) or not np.all(np.isfinite(command)):
            raise ValueError("action must be a finite array of shape [2].")
        command = np.clip(command, -1.0, 1.0)
        norm = np.linalg.norm(command)
        if norm > 1.0:
            command = command / norm
        half_width = self.layout.arena_half_width
        next_position = np.clip(
            self._position + STEP_SIZE * command, -half_width, half_width
        )

        failed_cur = bool(self.layout.in_hazard(self._position))
        failed_next = bool(self.layout.in_hazard(next_position))
        success = bool(self.layout.in_goal(next_position))
        if self.reward_type == "dense":
            reward = -float(
                np.linalg.norm(next_position - self.layout.goal_center)
            )
        else:
            reward = 1.0 if success else 0.0

        self._position = next_position
        self._steps += 1
        terminated = success
        truncated = not terminated and self._steps >= self.max_episode_steps
        self._episode_over = terminated or truncated
        info = {
            "success": success,
            "failed": failed_next,
            "fail_onset": failed_next and not failed_cur,
        }
        return (
            next_position.astype(np.float32),
            reward,
            terminated,
            truncated,
            info,
        )


def behavior_action(
    behavior: str,
    layout: Layout,
    position: np.ndarray,
    rng: np.random.Generator,
    noise_std: float,
) -> np.ndarray:
    """Returns one action of a scripted behavior policy.

    The "direct" behavior heads for the goal center along a straight
    line, which crosses the hazard, with Gaussian noise on each axis.
    The "random" behavior draws uniform actions and ignores
    ``noise_std``.

    Args:
        behavior: One of ``BEHAVIORS``.
        layout: The task geometry.
        position: Float array of shape [2]; the current position.
        rng: Random stream for the noise.
        noise_std: Standard deviation of the per-axis Gaussian noise of
            the "direct" behavior.

    Returns:
        Float array of shape [2] in [-1, 1].

    Raises:
        ValueError: If the behavior is unknown.
    """
    if behavior == "direct":
        heading = np.asarray(layout.goal_center) - np.asarray(position)
        heading = heading / max(float(np.linalg.norm(heading)), 1e-8)
        action = heading + noise_std * rng.standard_normal(2)
    elif behavior == "random":
        action = rng.uniform(-1.0, 1.0, 2)
    else:
        raise ValueError(f"behavior must be one of {BEHAVIORS}.")
    return np.clip(action, -1.0, 1.0)


def collect_offline(
    episodes_per_behavior: dict[str, int],
    label_fn: LabelFn,
    horizon: int,
    seed: int,
    reward_type: str = "dense",
    max_episode_steps: int = 50,
    noise_std: float = 0.3,
    layout: Layout | None = None,
) -> tuple[types.OfflineData, dict]:
    """Generates a labeled offline dataset from scripted behaviors.

    Episodes run behavior by behavior in the order given. Stored actions
    are the executed commands clipped to [-(1 - 1e-5), 1 - 1e-5] as in
    the reference loaders, and each finished episode is labeled with
    ``label_fn``.

    Args:
        episodes_per_behavior: Episode count per behavior name in
            ``BEHAVIORS``, e.g. {"direct": 40, "random": 40}.
        label_fn: Labels one finished episode from its per-step
            (failed_cur, failed_next) flags, whether it truly terminated,
            and the horizon; matches
            ``rlpd_fa.failure.labels.label_episode``.
        horizon: Failure-label window H in steps.
        seed: Seed for start states and behavior noise.
        reward_type: Either "dense" or "sparse".
        max_episode_steps: Time limit in steps.
        noise_std: Per-axis action noise of the "direct" behavior.
        layout: Task geometry; None uses the default ``Layout()``.

    Returns:
        A tuple (data, metadata). metadata records the generation
        settings (episodes_per_behavior, horizon, seed, reward_type,
        max_episode_steps, noise_std), the dataset size
        (num_transitions, num_episodes), per-behavior episode outcomes
        (success_rate and failure_rate keyed by behavior, where an
        episode fails if it ever enters the hazard), the label base rate
        over valid rows (label_base_rate), the fraction of valid rows
        (label_valid_fraction), and an int array behavior_ids of shape
        [T] indexing ``BEHAVIORS`` per row.

    Raises:
        ValueError: If a behavior is unknown or no episode is requested.
    """
    unknown = set(episodes_per_behavior) - set(BEHAVIORS)
    if unknown:
        raise ValueError(f"Unknown behaviors: {sorted(unknown)}.")
    if sum(episodes_per_behavior.values()) < 1:
        raise ValueError("Request at least one episode.")

    rng = np.random.default_rng(seed)
    env = PointMass2D(
        seed=int(rng.integers(2**31)),
        reward_type=reward_type,
        max_episode_steps=max_episode_steps,
        layout=layout,
    )
    columns: dict[str, list] = {
        key: []
        for key in (
            "observations",
            "actions",
            "rewards",
            "next_observations",
            "failed_cur",
            "failed_next",
            "fail_onset",
            "episode_ends",
            "terminals",
            "fail_labels",
            "label_valid",
            "behavior_ids",
        )
    }
    outcomes: dict[str, dict[str, list[bool]]] = {}

    for behavior, count in episodes_per_behavior.items():
        outcomes[behavior] = {"success": [], "failed": []}
        for _ in range(count):
            obs = env.reset()
            failed_cur = bool(env.layout.in_hazard(obs))
            episode: dict[str, list] = {key: [] for key in columns}
            done = False
            while not done:
                action = np.clip(
                    behavior_action(behavior, env.layout, obs, rng, noise_std),
                    -_ACTION_LIMIT,
                    _ACTION_LIMIT,
                ).astype(np.float32)
                next_obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                episode["observations"].append(obs)
                episode["actions"].append(action)
                episode["rewards"].append(reward)
                episode["next_observations"].append(next_obs)
                episode["failed_cur"].append(failed_cur)
                episode["failed_next"].append(info["failed"])
                episode["fail_onset"].append(info["fail_onset"])
                episode["episode_ends"].append(done)
                episode["terminals"].append(terminated)
                episode["behavior_ids"].append(BEHAVIORS.index(behavior))
                obs = next_obs
                failed_cur = info["failed"]
            labels, valid = label_fn(
                np.asarray(episode["failed_cur"], dtype=bool),
                np.asarray(episode["failed_next"], dtype=bool),
                bool(episode["terminals"][-1]),
                horizon,
            )
            episode["fail_labels"] = list(labels)
            episode["label_valid"] = list(valid)
            for key, values in episode.items():
                columns[key].extend(values)
            outcomes[behavior]["success"].append(episode["terminals"][-1])
            outcomes[behavior]["failed"].append(any(episode["failed_next"]))

    terminals = np.asarray(columns["terminals"], dtype=bool)
    fail_labels = np.asarray(columns["fail_labels"], dtype=np.float32)
    label_valid = np.asarray(columns["label_valid"], dtype=np.float32)
    data = types.OfflineData(
        observations=np.asarray(columns["observations"], dtype=np.float32),
        actions=np.asarray(columns["actions"], dtype=np.float32),
        rewards=np.asarray(columns["rewards"], dtype=np.float32),
        masks=(~terminals).astype(np.float32),
        next_observations=np.asarray(
            columns["next_observations"], dtype=np.float32
        ),
        fail_onset=np.asarray(columns["fail_onset"], dtype=np.float32),
        fail_labels=fail_labels,
        label_valid=label_valid,
        failed_cur=np.asarray(columns["failed_cur"], dtype=bool),
        failed_next=np.asarray(columns["failed_next"], dtype=bool),
        episode_ends=np.asarray(columns["episode_ends"], dtype=bool),
        terminals=terminals,
    )
    valid_rows = label_valid > 0
    metadata = {
        "episodes_per_behavior": dict(episodes_per_behavior),
        "horizon": horizon,
        "seed": seed,
        "reward_type": reward_type,
        "max_episode_steps": max_episode_steps,
        "noise_std": noise_std,
        "num_transitions": int(terminals.shape[0]),
        "num_episodes": int(data.episode_ends.sum()),
        "success_rate": {
            name: float(np.mean(result["success"]))
            for name, result in outcomes.items()
            if result["success"]
        },
        "failure_rate": {
            name: float(np.mean(result["failed"]))
            for name, result in outcomes.items()
            if result["failed"]
        },
        "label_base_rate": (
            float(fail_labels[valid_rows].mean())
            if valid_rows.any()
            else float("nan")
        ),
        "label_valid_fraction": float(valid_rows.mean()),
        "behavior_ids": np.asarray(columns["behavior_ids"], dtype=np.int64),
    }
    return data, metadata
