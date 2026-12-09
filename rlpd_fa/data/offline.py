"""Offline dataset loading with failure annotations.

Mirrors ``reference/upstream_jax/rlpd/data/d4rl_datasets.py`` as
recorded in ``docs/upstream_spec.md`` section 6 (action clipping, masks,
episode-boundary detection), then adds failure flags and horizon labels
per ``docs/implementation_spec.md`` section 7. Datasets download into
``$D4RL_DATASET_DIR``, which ``scripts/env.sh`` points at scratch.
"""

from collections.abc import Callable

import numpy as np

from rlpd_fa import types
from rlpd_fa.envs import failure_events

LabelFn = Callable[
    [np.ndarray, np.ndarray, np.ndarray, np.ndarray, int],
    tuple[np.ndarray, np.ndarray],
]


def load_offline(
    task: str,
    label_fn: LabelFn | None = None,
    horizon: int = 0,
) -> types.OfflineData:
    """Loads and annotates the offline dataset for a task.

    Args:
        task: D4RL environment name; loaded through
            ``d4rl.qlearning_dataset``.
        label_fn: Labels the whole dataset; matches
            ``rlpd_fa.failure.labels.compute_labels``. None leaves
            fail_labels zero and label_valid zero, so no row trains the
            predictor until real labels are written.
        horizon: Window H passed to ``label_fn``.

    Returns:
        The annotated transitions.
    """
    import d4rl
    import gym

    env = gym.make(task)
    dataset = d4rl.qlearning_dataset(env)

    # Action clipping as in the reference loader.
    limit = 1.0 - 1e-5
    actions = np.clip(dataset["actions"], -limit, limit)

    observations = dataset["observations"]
    next_observations = dataset["next_observations"]
    terminals = dataset["terminals"].astype(bool)
    num_rows = len(dataset["rewards"])

    # Episode boundaries as in the reference: a jump between the next
    # observation and the following observation, or a terminal.
    gaps = (
        np.linalg.norm(observations[1:] - next_observations[:-1], axis=-1)
        > 1e-6
    )
    episode_ends = np.zeros(num_rows, dtype=bool)
    episode_ends[:-1] = gaps | terminals[:-1]
    episode_ends[-1] = True

    failed_fn = failure_events.failed_state_fn(task)
    failed_cur = failed_fn(observations)
    failed_next = failed_fn(next_observations)
    fail_onset = (failed_next & ~failed_cur).astype(np.float32)

    if label_fn is None:
        fail_labels = np.zeros(num_rows, dtype=np.float32)
        label_valid = np.zeros(num_rows, dtype=np.float32)
    else:
        fail_labels, label_valid = label_fn(
            failed_cur, failed_next, episode_ends, terminals, horizon
        )

    return types.OfflineData(
        observations=observations.astype(np.float32),
        actions=actions.astype(np.float32),
        rewards=dataset["rewards"].astype(np.float32),
        masks=(1.0 - dataset["terminals"]).astype(np.float32),
        next_observations=next_observations.astype(np.float32),
        fail_onset=fail_onset,
        fail_labels=np.asarray(fail_labels, dtype=np.float32),
        label_valid=np.asarray(label_valid, dtype=np.float32),
        failed_cur=failed_cur,
        failed_next=failed_next,
        episode_ends=episode_ends,
        terminals=terminals,
    )
