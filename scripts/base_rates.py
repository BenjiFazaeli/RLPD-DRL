"""Reports failure base rates of the offline datasets.

Loads each requested task's offline data, applies the failure
predicates, and prints the fraction of failed states, the onset counts,
and a horizon-window positive estimate, so tasks with enough failure
signal can be chosen for the lambda sweep and so the viability of the
failure-aware comparison can be judged before jobs are submitted. The
window estimate here is a diagnostic approximation; the exact label
semantics live in ``rlpd_fa/failure/labels.py``.
"""

import argparse

import numpy as np

from rlpd_fa.data import offline


def _window_positive_estimate(
    fail_onset: np.ndarray, episode_ends: np.ndarray, horizon: int
) -> float:
    """Estimates the fraction of transitions within H steps of an onset.

    Args:
        fail_onset: Float array of shape [T]; 1.0 at onset transitions.
        episode_ends: Bool array of shape [T]; episode boundaries.
        horizon: Window length H.

    Returns:
        The fraction of transitions with an onset in the next H steps of
        the same episode.
    """
    total = len(fail_onset)
    positive = np.zeros(total, dtype=bool)
    steps_to_onset = np.inf
    for t in range(total - 1, -1, -1):
        if episode_ends[t]:
            steps_to_onset = np.inf
        if fail_onset[t] > 0:
            steps_to_onset = 0
        elif steps_to_onset <= horizon - 1:
            positive[t] = True
        steps_to_onset += 1
    return float(positive.mean())


def main() -> None:
    """Computes and prints base rates for the requested tasks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["antmaze-umaze-v2"],
        help="D4RL task names to analyze.",
    )
    parser.add_argument("--horizon", type=int, default=20)
    args = parser.parse_args()

    header = (
        "task transitions episodes failed_next_rate onset_count "
        "episodes_with_failure window_positive_rate"
    )
    print(header)
    for task in args.tasks:
        data = offline.load_offline(task)
        total = len(data.rewards)
        ends = np.flatnonzero(data.episode_ends)
        episodes = len(ends)
        onset = data.fail_onset.astype(bool)
        starts = np.concatenate([[0], ends[:-1] + 1])
        with_failure = sum(
            bool(onset[s : e + 1].any())
            for s, e in zip(starts, ends, strict=True)
        )
        window_rate = _window_positive_estimate(
            data.fail_onset, data.episode_ends, args.horizon
        )
        print(
            f"{task} {total} {episodes} "
            f"{float(data.failed_next.mean()):.6f} "
            f"{int(onset.sum())} {with_failure} {window_rate:.6f}"
        )


if __name__ == "__main__":
    main()
