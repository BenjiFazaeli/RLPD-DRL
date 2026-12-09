"""Training entry point for one job of agent-batched RLPD runs.

Reproduces the loop of
``reference/upstream_jax/train_finetuning.py``: random actions for the
first ``start_training`` steps, one UTD update per environment step
afterwards, periodic evaluation, and CSV logs under
``$RLPD_RESULTS_DIR/<job_id>/`` flushed after every write
(``docs/implementation_spec.md`` section 8).
"""

from rlpd_fa import config


def run(cfg: config.TrainConfig) -> None:
    """Trains all agents of one job to the step budget.

    Args:
        cfg: The training configuration for this job.
    """
    raise NotImplementedError


def main() -> None:
    """Parses command-line arguments and runs the job."""
    run(config.TrainConfig.from_args())


if __name__ == "__main__":
    main()
