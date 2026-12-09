"""Generates and optionally submits the Slurm jobs of the run matrix.

Builds sbatch invocations for the jobs in
``docs/implementation_spec.md`` section 9, passing every path as a
command-line argument (never in #SBATCH lines) and honoring
RLPD_SLURM_ACCOUNT and the partition variables when set.
"""


def main() -> None:
    """Parses --jobs and --submit, then generates or submits jobs."""
    raise NotImplementedError


if __name__ == "__main__":
    main()
