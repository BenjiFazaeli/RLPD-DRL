"""State predicates that define failure events per task.

Failure events are pure functions of state and never terminate episodes
(``docs/implementation_spec.md`` section 5): the AntMaze ant counts as
flipped when uprightness ``1 - 2 * (qx^2 + qy^2) < 0`` computed from the
torso quaternion (w, x, y, z) at ``qpos[3:7]``, and the Adroit pen counts
as dropped when the pen height falls below the threshold used by the
environment's own reward code. Both predicates read the observation: the
AntMaze observation starts with the full qpos, so the quaternion sits at
``obs[3:7]``, and the pen observation embeds the pen body position, so
its height sits at ``obs[-19]``. The adapter tests verify both layouts
against the simulator state.
"""

from collections.abc import Callable

import numpy as np

# Drop height from the pen task's own reward code: PenEnvV0.step in
# mj_envs/hand_manipulation_suite/pen_v0.py (philipjball/mj_envs fork,
# commit ce2d73bb) subtracts its dense drop penalty when the pen body
# height obj_pos[2] falls below 0.075.
PEN_DROP_HEIGHT = 0.075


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


def pen_dropped(state: np.ndarray) -> np.ndarray:
    """Reports whether the pen has fallen below the task's drop height.

    Mirrors the drop penalty in ``PenEnvV0.step``
    (``mj_envs/hand_manipulation_suite/pen_v0.py`` in the
    philipjball/mj_envs fork the reference README installs): the pen
    counts as dropped when the pen body's world height ``obj_pos[2]``
    is below 0.075, where ``obj_pos = data.body_xpos[obj_bid]``.
    ``PenEnvV0.get_obs`` concatenates ``qp[:-6]``, ``obj_pos`` (3),
    ``obj_vel`` (6), ``obj_orien`` (3), ``desired_orien`` (3),
    ``obj_pos - desired_pos`` (3), and ``obj_orien - desired_orien``
    (3), so the height always sits at observation index -19 whatever
    the hand's qpos size (index 26 of the 45-dimensional pen
    observation); the adapter test checks this against the simulator.

    Args:
        state: Float array of shape [..., obs_dim]; an Adroit pen
            observation laid out as above.

    Returns:
        Bool array of shape [...]; True where the pen height is below
        ``PEN_DROP_HEIGHT``.
    """
    state = np.asarray(state)
    return state[..., -19] < PEN_DROP_HEIGHT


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
    if task.startswith("pen"):
        return pen_dropped
    raise ValueError(f"No failure predicate is defined for {task!r}.")
