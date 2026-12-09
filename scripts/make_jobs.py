"""Generates and optionally submits the Slurm jobs of the run matrix.

Builds sbatch invocations for the jobs in
``docs/implementation_spec.md`` section 9 (J7 is dropped there),
passing every path as a
command-line argument (never in #SBATCH lines) and honoring
RLPD_SLURM_ACCOUNT and RLPD_GPU_PARTITION when set. GPU jobs request
the cuda13 node feature, which excludes the cards the CUDA 13 torch
wheels do not support (``docs/feasibility.md``); arms being compared
always share one device because they train in one batched process.
The lambda sweep J8 submits one job per lambda value, each four seeds,
which together form the 2 x 4 row of the matrix.
"""

import argparse
import os
import pathlib
import subprocess

_ANTMAZE = [
    "antmaze-umaze-v2",
    "antmaze-umaze-diverse-v2",
    "antmaze-medium-play-v2",
    "antmaze-medium-diverse-v2",
    "antmaze-large-play-v2",
    "antmaze-large-diverse-v2",
]

# Job id -> list of train argument lists (J8 expands to two jobs).
# Each benchmark job also exists as two half jobs, suffixed a and b,
# with five seeds each; both arms still share one device inside every
# half, so the pairing stays fair while each job fits the sixteen hour
# walltime cap (throughput measurements in implementation spec
# section 9).
JOBS: dict[str, list[list[str]]] = {
    f"J{i + 1}": [
        [
            "--task",
            task,
            "--job-id",
            f"J{i + 1}",
            "--seeds",
            *[str(s) for s in range(10)],
            "--arms",
            "baseline",
            "failure_aware",
        ]
    ]
    for i, task in enumerate(_ANTMAZE)
}
for _i, _task in enumerate(_ANTMAZE):
    for _suffix, _lo in (("a", 0), ("b", 5)):
        JOBS[f"J{_i + 1}{_suffix}"] = [
            [
                "--task",
                _task,
                "--job-id",
                f"J{_i + 1}{_suffix}",
                "--seeds",
                *[str(s) for s in range(_lo, _lo + 5)],
                "--arms",
                "baseline",
                "failure_aware",
            ]
        ]
JOBS["J8"] = [
    [
        "--task",
        "antmaze-umaze-v2",
        "--job-id",
        f"J8-lam{lam}",
        "--seeds",
        *[str(s) for s in range(10)],
        "--arms",
        "failure_aware",
        "--lam",
        str(lam),
    ]
    for lam in (0.1, 1.0)
]


def _sbatch_command(
    train_args: list[str], args: argparse.Namespace
) -> list[str]:
    """Builds one sbatch invocation.

    Args:
        train_args: Arguments for ``rlpd_fa.train``.
        args: Parsed command-line options.

    Returns:
        The sbatch argument list.
    """
    repo_root = str(pathlib.Path(__file__).resolve().parents[1])
    results = os.environ.get("RLPD_RESULTS_DIR", ".")
    command = [
        "sbatch",
        "--partition",
        os.environ.get("RLPD_GPU_PARTITION", args.partition),
        "--gres=gpu:1"
        if args.gpu_type == "any"
        else f"--gres=gpu:{args.gpu_type}:1",
        "--constraint",
        "cuda13",
        "--cpus-per-task",
        str(args.cpus),
        "--mem",
        args.mem,
        "--time",
        args.time,
        "--output",
        os.path.join(results, "slurm-%j.out"),
    ]
    account = os.environ.get("RLPD_SLURM_ACCOUNT")
    if account:
        command += ["--account", account]
    command += [
        os.path.join(repo_root, "slurm", "job.sbatch"),
        repo_root,
        *train_args,
    ]
    return command


def main() -> None:
    """Parses --jobs and --submit, then generates or submits jobs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--jobs", nargs="+", required=True, choices=sorted(JOBS)
    )
    parser.add_argument(
        "--submit",
        action="store_true",
        help="Submit instead of printing the commands.",
    )
    parser.add_argument("--partition", default="coc-gpu")
    parser.add_argument(
        "--gpu-type",
        default="any",
        choices=("any", "l40s", "a100", "a40"),
        help="Pin a card type, or any card on a cuda13 node. The "
        "constraint excludes the cards the CUDA 13 torch wheels do "
        "not support.",
    )
    parser.add_argument("--cpus", type=int, default=9)
    parser.add_argument("--mem", default="48G")
    parser.add_argument("--time", default="16:00:00")
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Pass --compile to rlpd_fa.train.",
    )
    args = parser.parse_args()

    for job_id in args.jobs:
        for train_args in JOBS[job_id]:
            if args.compile:
                train_args = [*train_args, "--compile"]
            command = _sbatch_command(train_args, args)
            if args.submit:
                subprocess.run(command, check=True)
            else:
                printable = " ".join(
                    f'"{part}"' if " " in part else part for part in command
                )
                print(printable)


if __name__ == "__main__":
    main()
