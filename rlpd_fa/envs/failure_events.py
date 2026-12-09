"""State predicates that define failure events per task.

Failure events are pure functions of state and never terminate episodes
(``docs/implementation_spec.md`` section 5): the AntMaze ant counts as
flipped when uprightness ``1 - 2 * (qx^2 + qy^2) < 0`` computed from the
torso quaternion (w, x, y, z) at ``qpos[3:7]``, and the Adroit pen counts
as dropped when the pen height falls below the threshold used by the
environment's own reward code.
"""

from collections.abc import Callable

import numpy as np


def antmaze_flipped(qpos: np.ndarray) -> bool:
    """Reports whether the ant torso is flipped past horizontal.

    Args:
        qpos: Float array of generalized positions with the torso
            quaternion (w, x, y, z) at indices 3:7.

    Returns:
        True when uprightness ``1 - 2 * (qx^2 + qy^2)`` is negative.
    """
    raise NotImplementedError


def pen_dropped(env) -> bool:
    """Reports whether the pen has fallen below the task's threshold.

    Args:
        env: The unwrapped Adroit pen environment exposing the pen body
            position used by its reward code.

    Returns:
        True when the pen height is below the drop threshold.
    """
    raise NotImplementedError


def failed_state_fn(task: str) -> Callable[..., bool]:
    """Returns the failure predicate for a task.

    Args:
        task: Environment name.

    Returns:
        A callable evaluating the task's failure predicate on the
        current state.

    Raises:
        ValueError: If the task has no failure predicate.
    """
    raise NotImplementedError
