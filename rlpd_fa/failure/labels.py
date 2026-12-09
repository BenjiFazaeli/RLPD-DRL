"""Horizon labels for failure prediction.

Implements the label semantics of ``docs/implementation_spec.md``
section 7: a non-failed state is labeled 1 if a failed state is reached
within H steps in the same episode, 0 if the window was fully observed or
the episode truly terminated first, and invalid if the state is already
failed or the episode was truncated before the window closed without a
failure.
"""

import numpy as np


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
    raise NotImplementedError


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
        horizon: Window length H in steps.

    Returns:
        A tuple (labels, valid) of float arrays of shape [L] following
        the module's label semantics.
    """
    raise NotImplementedError
