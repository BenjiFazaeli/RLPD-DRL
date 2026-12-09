#!/usr/bin/env bash
# Generic training job. Every path and setting arrives as an argument,
# never in an #SBATCH line, because the repository path contains spaces.
# scripts/make_jobs.py submits it as
#   sbatch <resources> slurm/job.sbatch <repo_root> <train arguments>
#SBATCH --job-name=rlpd
#SBATCH --nodes=1
set -euo pipefail

REPO_ROOT="$1"
shift
cd "$REPO_ROOT"
source "scripts/env.sh"
source "scripts/setup_env.sh"
exec uv run --no-sync python -m rlpd_fa.train "$@"
