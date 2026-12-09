"""D4RL environment adapter with failure-event info.

Wraps gym environments the way
``reference/upstream_jax/rlpd/wrappers/__init__.py`` does (single
precision, seeding, actions rescaled to [-1, 1], clipped), converts the
legacy done flag into (terminated, truncated), and adds the bools
``success``, ``failed``, and ``fail_onset`` to step info. Failure events
never terminate episodes (``docs/implementation_spec.md`` section 5).
"""

import numpy as np


class D4RLEnvAdapter:
    """EnvAdapter over a wrapped D4RL gym environment."""

    def __init__(self, task: str, seed: int):
        """Creates and wraps the task environment.

        Args:
            task: D4RL environment name, e.g. "antmaze-umaze-v2".
            seed: Seed for the environment and its spaces.
        """
        raise NotImplementedError

    def reset(self, seed: int | None = None) -> np.ndarray:
        """Resets the environment.

        Args:
            seed: Optional seed applied before resetting.

        Returns:
            The initial observation, a float array of shape [obs_dim].
        """
        raise NotImplementedError

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Advances the environment by one action.

        Args:
            action: Float array of shape [act_dim], in [-1, 1].

        Returns:
            A tuple (obs, reward, terminated, truncated, info) with the
            failure bools required by the EnvAdapter protocol.
        """
        raise NotImplementedError


def make_env(task: str, seed: int) -> D4RLEnvAdapter:
    """Builds a seeded adapter for the task.

    Args:
        task: D4RL environment name.
        seed: Environment seed (evaluation environments pass seed + 42).

    Returns:
        A ready-to-use adapter.
    """
    raise NotImplementedError
