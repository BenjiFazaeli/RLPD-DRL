"""A 2D point-mass toy task with a hazard region, for sanity checks.

A small environment with analytically known failure states, used by the
notebooks to validate labels, the predictor, and the actor penalty
without MuJoCo.
"""

import numpy as np


class PointMass2D:
    """EnvAdapter for a velocity-controlled point mass with a hazard.

    The agent steers a point mass toward a goal; entering the hazard
    region is the failure event, and reaching the goal is success.
    Failure never terminates the episode.
    """

    def __init__(self, seed: int):
        """Creates the task.

        Args:
            seed: Seed for the initial-state stream.
        """
        raise NotImplementedError

    def reset(self, seed: int | None = None) -> np.ndarray:
        """Resets the point mass to a random start.

        Args:
            seed: Optional seed applied before resetting.

        Returns:
            The initial observation, a float array of shape [obs_dim].
        """
        raise NotImplementedError

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Advances the point mass by one velocity command.

        Args:
            action: Float array of shape [2], in [-1, 1].

        Returns:
            A tuple (obs, reward, terminated, truncated, info) with the
            failure bools required by the EnvAdapter protocol.
        """
        raise NotImplementedError
