"""Offline dataset loading with failure annotations.

Mirrors ``reference/upstream_jax/rlpd/data/d4rl_datasets.py`` and, for
the Adroit pen-binary task, ``rlpd/data/binary_datasets.py`` as recorded
in ``docs/upstream_spec.md`` section 6 (action clipping, masks,
episode-boundary detection, 90 percent trajectory splits, reward
trimming, terminal removal), then adds failure flags and horizon labels
per ``docs/implementation_spec.md`` section 7. D4RL datasets download
into ``$D4RL_DATASET_DIR``; the AWAC demonstrations are read from
``$RLPD_DATA_DIR/awac-data``. ``scripts/env.sh`` points both at scratch.
"""

import os
from collections.abc import Callable

import numpy as np

from rlpd_fa import types
from rlpd_fa.envs import failure_events

LabelFn = Callable[
    [np.ndarray, np.ndarray, np.ndarray, np.ndarray, int],
    tuple[np.ndarray, np.ndarray],
]

# First-90-percent trajectory split used by the reference BinaryDataset,
# which takes it from the AWAC experiment configuration in rlkit.
_AWAC_SPLIT = 0.9


def load_offline(
    task: str,
    label_fn: LabelFn | None = None,
    horizon: int = 0,
    include_bc_data: bool = True,
) -> types.OfflineData:
    """Loads and annotates the offline dataset for a task.

    Args:
        task: Environment name. Tasks starting with "pen" load the AWAC
            demonstrations the reference BinaryDataset reads; everything
            else is loaded through ``d4rl.qlearning_dataset``.
        label_fn: Labels the whole dataset; matches
            ``rlpd_fa.failure.labels.compute_labels``. None leaves
            fail_labels zero and label_valid zero, so no row trains the
            predictor until real labels are written.
        horizon: Window H passed to ``label_fn``.
        include_bc_data: Adroit tasks only; append the behavior-cloning
            demonstrations as the reference does by default.

    Returns:
        The annotated transitions.

    Raises:
        FileNotFoundError: An Adroit task's demonstration files are not
            in ``$RLPD_DATA_DIR/awac-data``.
    """
    if task.startswith("pen"):
        dataset = _load_awac_binary(task, include_bc_data)
    else:
        dataset = _load_d4rl(task)

    observations = dataset["observations"]
    next_observations = dataset["next_observations"]
    terminals = dataset["terminals"]
    episode_ends = dataset["episode_ends"]
    num_rows = len(dataset["rewards"])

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
        actions=dataset["actions"].astype(np.float32),
        rewards=dataset["rewards"].astype(np.float32),
        masks=(1.0 - terminals).astype(np.float32),
        next_observations=next_observations.astype(np.float32),
        fail_onset=fail_onset,
        fail_labels=np.asarray(fail_labels, dtype=np.float32),
        label_valid=np.asarray(label_valid, dtype=np.float32),
        failed_cur=failed_cur,
        failed_next=failed_next,
        episode_ends=episode_ends,
        terminals=terminals,
    )


def _episode_ends(
    observations: np.ndarray,
    next_observations: np.ndarray,
    terminals: np.ndarray,
) -> np.ndarray:
    """Detects episode boundaries the way the reference loaders do.

    A transition ends its episode when the following observation does
    not continue from its next observation (a jump larger than 1e-6), or
    when it is terminal; the last transition always ends one.

    Args:
        observations: Float array of shape [T, obs_dim].
        next_observations: Float array of shape [T, obs_dim].
        terminals: Bool array of shape [T].

    Returns:
        Bool array of shape [T]; True where an episode ends.
    """
    num_rows = len(terminals)
    gaps = (
        np.linalg.norm(observations[1:] - next_observations[:-1], axis=-1)
        > 1e-6
    )
    episode_ends = np.zeros(num_rows, dtype=bool)
    episode_ends[:-1] = gaps | terminals[:-1]
    episode_ends[-1] = True
    return episode_ends


def _clip_actions(actions: np.ndarray) -> np.ndarray:
    """Clips actions to [-(1 - 1e-5), 1 - 1e-5] as the reference does."""
    limit = 1.0 - 1e-5
    return np.clip(actions, -limit, limit)


def _load_d4rl(task: str) -> dict[str, np.ndarray]:
    """Loads a task through d4rl and normalizes it to loader keys.

    Mirrors ``D4RLDataset`` in
    ``reference/upstream_jax/rlpd/data/d4rl_datasets.py``.

    Args:
        task: D4RL environment name.

    Returns:
        A dict with float arrays observations, actions, rewards,
        next_observations and bool arrays terminals, episode_ends, each
        over T transitions.
    """
    import d4rl
    import gym

    env = gym.make(task)
    dataset = d4rl.qlearning_dataset(env)
    terminals = dataset["terminals"].astype(bool)
    return {
        "observations": dataset["observations"],
        "actions": _clip_actions(dataset["actions"]),
        "rewards": dataset["rewards"],
        "next_observations": dataset["next_observations"],
        "terminals": terminals,
        "episode_ends": _episode_ends(
            dataset["observations"], dataset["next_observations"], terminals
        ),
    }


def _load_awac_file(filename: str) -> np.ndarray:
    """Loads one AWAC demonstration file from the data directory.

    Args:
        filename: File name inside ``$RLPD_DATA_DIR/awac-data``.

    Returns:
        The pickled trajectory array stored in the file.

    Raises:
        FileNotFoundError: The data directory or the file is missing.
    """
    data_dir = os.environ.get("RLPD_DATA_DIR", "")
    if not data_dir:
        raise FileNotFoundError(
            "RLPD_DATA_DIR is not set; source scripts/env.sh, then place "
            f"the AWAC demonstrations (including {filename}) in "
            "$RLPD_DATA_DIR/awac-data."
        )
    path = os.path.join(data_dir, "awac-data", filename)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"AWAC demonstration file not found: {path}. Unpack the "
            "demonstrations from the reference RLPD README (its Google "
            "Drive link) into that directory."
        )
    return np.load(path, allow_pickle=True)


def _process_expert_trajectories(
    trajectories: np.ndarray,
) -> dict[str, np.ndarray]:
    """Flattens expert demonstration trajectories into transitions.

    Mirrors ``process_expert_dataset`` in
    ``reference/upstream_jax/rlpd/data/binary_datasets.py``: states come
    from each step's ``state_observation`` entry, and each trajectory's
    reward array drops its extra trailing entry, as rlkit's path loader
    also does.

    Args:
        trajectories: Object array of per-trajectory dicts with keys
            observations, next_observations, actions, rewards,
            terminals.

    Returns:
        A dict of float32 arrays over all transitions with keys
        observations, next_observations, actions, rewards, terminals.
    """
    observations = []
    next_observations = []
    actions = []
    rewards = []
    terminals = []
    for trajectory in trajectories:
        observations.append(
            np.vstack(
                [
                    step["state_observation"]
                    for step in trajectory["observations"]
                ]
            )
        )
        next_observations.append(
            np.vstack(
                [
                    step["state_observation"]
                    for step in trajectory["next_observations"]
                ]
            )
        )
        actions.append(np.vstack(list(trajectory["actions"])))
        rewards.append(trajectory["rewards"][:-1])
        terminals.append(trajectory["terminals"])
    return {
        "observations": np.concatenate(observations, dtype=np.float32),
        "next_observations": np.concatenate(
            next_observations, dtype=np.float32
        ),
        "actions": np.concatenate(actions, dtype=np.float32),
        "rewards": np.concatenate(rewards, dtype=np.float32),
        "terminals": np.concatenate(terminals, dtype=np.float32),
    }


def _process_bc_trajectories(
    trajectories: np.ndarray,
) -> dict[str, np.ndarray]:
    """Flattens behavior-cloning trajectories into transitions.

    Mirrors ``process_bc_dataset`` in
    ``reference/upstream_jax/rlpd/data/binary_datasets.py``: every key
    without "info" in its name is concatenated across trajectories and
    squeezed.

    Args:
        trajectories: Object array of per-trajectory dicts of arrays.

    Returns:
        A dict of float32 arrays over all transitions.
    """
    keys = [key for key in trajectories[0] if "info" not in key]
    return {
        key: np.concatenate(
            [trajectory[key] for trajectory in trajectories],
            dtype=np.float32,
        ).squeeze()
        for key in keys
    }


def _load_awac_binary(
    task: str, include_bc_data: bool
) -> dict[str, np.ndarray]:
    """Loads the AWAC demonstrations for an Adroit binary task.

    Mirrors ``BinaryDataset`` in
    ``reference/upstream_jax/rlpd/data/binary_datasets.py``: the first
    90 percent of the expert trajectories in ``{pen}2_sparse.npy``, plus,
    when BC data is included, the first 90 percent of
    ``{pen}_bc_sparse4.npy``; actions clipped; episode boundaries
    detected from the original terminals, which are then removed so every
    transition bootstraps (all masks 1).

    Args:
        task: Adroit environment name, e.g. "pen-binary-v0".
        include_bc_data: Append the behavior-cloning demonstrations.

    Returns:
        A dict with float arrays observations, actions, rewards,
        next_observations and bool arrays terminals (all False),
        episode_ends, each over T transitions.

    Raises:
        FileNotFoundError: The demonstration files are missing from
            ``$RLPD_DATA_DIR/awac-data``.
    """
    prefix = task.split("-")[0]

    expert = _load_awac_file(f"{prefix}2_sparse.npy")
    expert = expert[: int(_AWAC_SPLIT * len(expert))]
    dataset = _process_expert_trajectories(expert)

    if include_bc_data:
        bc = _load_awac_file(f"{prefix}_bc_sparse4.npy")
        bc = bc[: int(_AWAC_SPLIT * len(bc))]
        bc = _process_bc_trajectories(bc)
        dataset = {
            key: np.concatenate([dataset[key], bc[key]]) for key in dataset
        }

    stored_terminals = dataset["terminals"].astype(bool)
    episode_ends = _episode_ends(
        dataset["observations"], dataset["next_observations"], stored_terminals
    )
    # remove_terminals=True in the reference zeroes the stored terminals
    # after boundary detection, so no transition is treated as a true
    # termination and every mask is 1.
    terminals = np.zeros_like(stored_terminals)

    return {
        "observations": dataset["observations"],
        "actions": _clip_actions(dataset["actions"]),
        "rewards": dataset["rewards"],
        "next_observations": dataset["next_observations"],
        "terminals": terminals,
        "episode_ends": episode_ends,
    }
