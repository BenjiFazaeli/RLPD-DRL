"""Plots learning curves and final scores from results directories.

Accepts several results roots so runs from different people can be
combined, per ``docs/implementation_spec.md`` section 8. For each task
it plots the mean normalized score across seeds per arm with a one
standard deviation band, as the paper reports, and writes a final
evaluation table.
"""

import argparse
import os
import pathlib

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def _load(results_dirs: list[str]) -> pd.DataFrame:
    """Reads and concatenates every eval.csv under the given roots.

    Args:
        results_dirs: Results roots containing <job_id>/eval.csv files.

    Returns:
        One frame with an added arm_name column.
    """
    frames = []
    for root in results_dirs:
        for path in pathlib.Path(root).glob("*/eval.csv"):
            frames.append(pd.read_csv(path))
    if not frames:
        raise FileNotFoundError("No eval.csv found under the given roots.")
    data = pd.concat(frames, ignore_index=True)
    data["arm_name"] = np.where(
        (data["lam"] == 0.0) & (data["shaping_coef"] == 0.0),
        "baseline",
        np.where(
            data["lam"] > 0.0,
            "lam " + data["lam"].astype(str),
            "shaping " + data["shaping_coef"].astype(str),
        ),
    )
    return data


def _plot_task(task_data: pd.DataFrame, task: str, out_dir: str) -> None:
    """Writes one learning-curve figure for a task.

    Args:
        task_data: Rows of one task.
        task: Task name used in the file name and title.
        out_dir: Output directory.
    """
    fig, (ax_score, ax_fail) = plt.subplots(1, 2, figsize=(11, 4))
    for arm, arm_data in task_data.groupby("arm_name"):
        grouped = arm_data.groupby("env_step")
        for ax, column in (
            (ax_score, "normalized_score"),
            (ax_fail, "failure_rate"),
        ):
            mean = grouped[column].mean()
            std = grouped[column].std().fillna(0.0)
            ax.plot(mean.index, mean.values, label=arm)
            ax.fill_between(
                mean.index,
                (mean - std).values,
                (mean + std).values,
                alpha=0.25,
            )
    ax_score.set_title(f"{task} normalized score")
    ax_fail.set_title(f"{task} failure rate")
    for ax in (ax_score, ax_fail):
        ax.set_xlabel("environment steps")
        ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"{task}.png"), dpi=150)
    plt.close(fig)


def main() -> None:
    """Parses results directories and writes the figures and table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dirs", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    data = _load(args.results_dirs)
    for task, task_data in data.groupby("task"):
        _plot_task(task_data, str(task), args.out)

    final_step = data.groupby(["task"])["env_step"].transform("max")
    final = data[data["env_step"] == final_step]
    table = (
        final.groupby(["task", "arm_name"])
        .agg(
            score_mean=("normalized_score", "mean"),
            score_std=("normalized_score", "std"),
            failure_mean=("failure_rate", "mean"),
            seeds=("seed", "nunique"),
        )
        .round(2)
    )
    table.to_csv(os.path.join(args.out, "final_eval.csv"))
    print(table.to_string())


if __name__ == "__main__":
    main()
