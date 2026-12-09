"""State predicates that define failure events per task.

Failure events are pure functions of state and never terminate episodes
(``docs/implementation_spec.md`` section 5): the AntMaze ant counts as
flipped when uprightness ``1 - 2 * (qx^2 + qy^2) < 0`` computed from the
torso quaternion (w, x, y, z) at ``qpos[3:7]``, and the Adroit pen counts
as dropped when the pen height falls below the threshold used by the
environment's own reward code. The AntMaze observation starts with the
full qpos, so the quaternion also sits at ``obs[3:7]``; the adapter test
verifies that equality against the simulator state.
"""

from collections.abc import Callable

import numpy as np


def antmaze_flipped(state: np.ndarray) -> np.ndarray:
    """Reports whether the ant torso is flipped past horizontal.

    Args:
        state: Float array of shape [..., >= 7]; an AntMaze observation
            or qpos vector with the torso quaternion (w, x, y, z) at
            indices 3:7.

    Returns:
        Bool array of shape [...]; True where uprightness
        ``1 - 2 * (qx^2 + qy^2)`` is negative.
    """
    state = np.asarray(state)
    qx = state[..., 4]
    qy = state[..., 5]
    uprightness = 1.0 - 2.0 * (qx**2 + qy**2)
    return uprightness < 0.0


def pen_dropped(env) -> bool:
    """Reports whether the pen has fallen below the task's threshold.

    Args:
        env: The unwrapped Adroit pen environment exposing the pen body
            position used by its reward code.

    Returns:
        True when the pen height is below the drop threshold.

    Raises:
        NotImplementedError: The optional pen-binary task is not wired
            up yet; it follows once the AntMaze pipeline is validated.
    """
    raise NotImplementedError(
        "pen-binary support follows after AntMaze validation."
    )


def failed_state_fn(task: str) -> Callable[[np.ndarray], np.ndarray]:
    """Returns the observation-based failure predicate for a task.

    Args:
        task: Environment name.

    Returns:
        A callable mapping observations of shape [..., obs_dim] to bool
        arrays of shape [...].

    Raises:
        ValueError: If the task has no failure predicate.
    """
    if task.startswith("antmaze"):
        return antmaze_flipped
    raise ValueError(f"No failure predicate is defined for {task!r}.")
