"""Horizon labels for failure prediction.

Implements the label semantics frozen in ``rlpd_fa/types.py``: a
transition t whose state is not failed is labeled 1 if a failed state
``s_{t+k}``, ``1 <= k <= H``, is reached in the same episode, labeled 0
if the whole window was observed or the episode truly terminated first,
and excluded otherwise. A failed state ``s_{t+k}`` corresponds to
``failed_next[t + k - 1]``, so the window over next-state flags is
``failed_next[t : t + H]`` clipped at the episode end. An unknown future
is never treated as safe.
"""

import numpy as np


def label_episode(
    failed_cur: np.ndarray,
    failed_next: np.ndarray,
    terminated: bool,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Labels the transitions of one finished episode.

    Args:
        failed_cur: Bool array of shape [L]; per-step current-state
            failure flags for an episode of length L.
        failed_next: Bool array of shape [L]; per-step next-state failure
            flags.
        terminated: Whether the episode truly terminated (not a time
            limit).
        horizon: Window length H in steps; must be positive.

    Returns:
        A tuple (labels, valid) of float arrays of shape [L] following
        the module's label semantics.

    Raises:
        ValueError: If horizon is not positive or shapes disagree.
    """
    failed_cur = np.asarray(failed_cur, dtype=bool)
    failed_next = np.asarray(failed_next, dtype=bool)
    if horizon < 1:
        raise ValueError("horizon must be positive.")
    if failed_cur.shape != failed_next.shape:
        raise ValueError("failed_cur and failed_next must match.")
    length = len(failed_cur)
    labels = np.zeros(length, dtype=np.float32)
    valid = np.zeros(length, dtype=np.float32)
    if length == 0:
        return labels, valid

    # Distance from t to the next failed next-state at or after t.
    next_fail = np.full(length, np.inf)
    fail_positions = np.flatnonzero(failed_next)
    next_fail[fail_positions] = fail_positions
    next_fail = np.minimum.accumulate(next_fail[::-1])[::-1]
    distance = next_fail - np.arange(length)

    positive = distance <= horizon - 1
    # The window of transition t is fully observed when H next-state
    # flags exist before the episode ends, or the episode truly
    # terminated, in which case there is no unobserved future.
    window_closed = np.arange(length) <= length - horizon
    if terminated:
        window_closed = np.ones(length, dtype=bool)

    labels[positive] = 1.0
    valid[positive | window_closed] = 1.0
    labels[failed_cur] = 0.0
    valid[failed_cur] = 0.0
    return labels, valid


def compute_labels(
    failed_cur: np.ndarray,
    failed_next: np.ndarray,
    episode_ends: np.ndarray,
    terminals: np.ndarray,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Labels every transition of a dataset.

    Args:
        failed_cur: Bool array of shape [T]; the current state is failed.
        failed_next: Bool array of shape [T]; the next state is failed.
        episode_ends: Bool array of shape [T]; last transition of its
            episode.
        terminals: Bool array of shape [T]; true termination (not a time
            limit).
        horizon: Window length H in steps.

    Returns:
        A tuple (labels, valid) of float arrays of shape [T] following
        the module's label semantics.
    """
    failed_cur = np.asarray(failed_cur, dtype=bool)
    failed_next = np.asarray(failed_next, dtype=bool)
    episode_ends = np.asarray(episode_ends, dtype=bool)
    terminals = np.asarray(terminals, dtype=bool)
    total = len(failed_cur)
    labels = np.zeros(total, dtype=np.float32)
    valid = np.zeros(total, dtype=np.float32)
    ends = np.flatnonzero(episode_ends)
    start = 0
    for end in ends:
        segment = slice(start, end + 1)
        seg_labels, seg_valid = label_episode(
            failed_cur[segment],
            failed_next[segment],
            bool(terminals[segment].any()),
            horizon,
        )
        labels[segment] = seg_labels
        valid[segment] = seg_valid
        start = end + 1
    return labels, valid
