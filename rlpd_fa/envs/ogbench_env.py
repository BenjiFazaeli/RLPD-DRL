"""OGBench single-task environment adapter (fallback benchmark).

Provides the same EnvAdapter interface as the D4RL adapter for OGBench
tasks, used only if the legacy D4RL stack cannot be installed
(``docs/implementation_spec.md`` section 5).
"""

import numpy as np


class OGBenchEnvAdapter:
    """EnvAdapter over an OGBench single-task environment."""

    def __init__(self, task: str, seed: int):
        """Creates and wraps the task environment.

        Args:
            task: OGBench single-task environment name.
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
