"""Training configuration with reference defaults and per-task overrides.

Defaults mirror the reference configuration chain
``reference/upstream_jax/configs/td_config.py`` ->
``configs/sac_config.py`` -> ``configs/rlpd_config.py`` as recorded in
``docs/upstream_spec.md`` section 3. Per-task overrides reproduce the
README command lines of the reference, and arms are the per-agent
(lam, shaping_coef) pairs fixed in ``docs/implementation_spec.md``
section 5.
"""

import argparse
import dataclasses
import os

# Arm coefficients (lam, shaping_coef) from the implementation spec:
# baseline, failure-aware with the initial lam, and the shaping control.
ARM_COEFFICIENTS: dict[str, tuple[float, float]] = {
    "baseline": (0.0, 0.0),
    "failure_aware": (0.3, 0.0),
    "shaping_control": (0.0, 5.0),
}

# Sweep values for the failure-aware lam, per implementation spec
# section 5.
LAM_SWEEP: tuple[float, ...] = (0.1, 1.0)


@dataclasses.dataclass
class TrainConfig:
    """Hyperparameters for one training job of S agents in lockstep.

    One job trains ``len(arms) * len(seeds)`` independent agents; agent s
    uses ``arms[s // len(seeds)]`` and ``seeds[s % len(seeds)]``.

    Attributes:
        task: Environment name, e.g. "antmaze-umaze-v2".
        seeds: Per-agent seeds within each arm.
        arms: (lam, shaping_coef) pairs, one per arm.
        max_steps: Environment steps per agent.
        start_training: Steps of uniform random actions before policy
            actions and updates begin.
        utd_ratio: Critic updates per environment step.
        batch_size: Rows per mini-batch (half offline, half online).
        offline_ratio: Fraction of each update batch drawn offline.
        eval_interval: Environment steps between evaluations.
        log_interval: Environment steps between train.csv rows.
        eval_episodes: Episodes per periodic evaluation.
        final_eval_episodes: Episodes for the final evaluation.
        actor_lr: Actor Adam learning rate.
        critic_lr: Critic Adam learning rate.
        temp_lr: Temperature Adam learning rate.
        risk_lr: Failure-predictor Adam learning rate.
        hidden_dims: Hidden layer widths for actor and critic trunks.
        discount: Reward discount factor.
        tau: Polyak coefficient for target-critic updates.
        num_qs: Critic ensemble size E.
        num_min_qs: Target subset size whose minimum forms the backup.
        critic_layer_norm: Whether critic trunks use LayerNorm.
        init_temperature: Initial SAC temperature.
        target_entropy: Entropy target; None means -act_dim / 2.
        backup_entropy: Whether the critic target subtracts the entropy
            term.
        horizon: Failure-label window H in steps.
        include_bc_data: Whether Adroit binary tasks include BC data.
        compile_update: Whether torch.compile wraps the critic update.
            The traced step runs the same operations, so this is a
            throughput knob, not an algorithm change; it defaults off
            and stays off for benchmark jobs until validated.
        device: Torch device string.
        job_id: Identifier for the results subdirectory.
        results_dir: Results root; empty means $RLPD_RESULTS_DIR.
    """

    task: str
    seeds: tuple[int, ...] = tuple(range(10))
    arms: tuple[tuple[float, float], ...] = (
        ARM_COEFFICIENTS["baseline"],
        ARM_COEFFICIENTS["failure_aware"],
    )
    # Budget and schedule from implementation spec section 5 and the
    # reference README commands (docs/upstream_spec.md section 5).
    max_steps: int = 300_000
    start_training: int = 5_000
    utd_ratio: int = 20
    batch_size: int = 256
    offline_ratio: float = 0.5
    eval_interval: int = 10_000
    log_interval: int = 1_000
    eval_episodes: int = 100
    final_eval_episodes: int = 100
    # Learning rates from configs/td_config.py and configs/sac_config.py.
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    temp_lr: float = 3e-4
    risk_lr: float = 3e-4
    # Network and SAC defaults from configs/td_config.py,
    # configs/sac_config.py, and configs/rlpd_config.py.
    hidden_dims: tuple[int, ...] = (256, 256)
    discount: float = 0.99
    tau: float = 0.005
    num_qs: int = 10
    num_min_qs: int = 2
    critic_layer_norm: bool = True
    init_temperature: float = 1.0
    target_entropy: float | None = None
    backup_entropy: bool = True
    # Failure-aware settings from implementation spec sections 5 and 7.
    horizon: int = 20
    include_bc_data: bool = True
    compile_update: bool = False
    device: str = "cuda"
    job_id: str = "dev"
    results_dir: str = ""

    def __post_init__(self) -> None:
        """Applies per-task overrides and resolves the results root."""
        if self.task.startswith("antmaze"):
            # Reference README AntMaze flags: backup_entropy=False,
            # hidden_dims=(256, 256, 256), num_min_qs=1; horizon from
            # implementation spec section 5.
            self.backup_entropy = False
            self.hidden_dims = (256, 256, 256)
            self.num_min_qs = 1
            self.horizon = 20
        elif self.task.startswith("pen"):
            # Reference README Adroit flags: backup_entropy=False,
            # hidden_dims=(256, 256, 256); num_min_qs keeps the
            # rlpd_config value 2; horizon from the implementation spec.
            self.backup_entropy = False
            self.hidden_dims = (256, 256, 256)
            self.horizon = 10
        if not self.results_dir:
            self.results_dir = os.environ.get("RLPD_RESULTS_DIR", "")

    @property
    def num_agents(self) -> int:
        """Number of agents S trained in lockstep (arms x seeds)."""
        return len(self.arms) * len(self.seeds)

    @property
    def reward_shift(self) -> float:
        """Reward shift applied at sampling time (-1 on AntMaze)."""
        return -1.0 if self.task.startswith("antmaze") else 0.0

    @classmethod
    def from_args(cls, argv: list[str] | None = None) -> "TrainConfig":
        """Builds a config from command-line arguments.

        Args:
            argv: Argument list to parse; None means ``sys.argv[1:]``.

        Returns:
            A TrainConfig with task overrides applied.
        """
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--task", required=True, help="Task name.")
        parser.add_argument(
            "--seeds",
            type=int,
            nargs="+",
            default=list(range(10)),
            help="Per-arm agent seeds.",
        )
        parser.add_argument(
            "--arms",
            nargs="+",
            default=["baseline", "failure_aware"],
            choices=sorted(ARM_COEFFICIENTS),
            help="Named arms to train.",
        )
        parser.add_argument(
            "--lam",
            type=float,
            default=None,
            help="Override lam for the failure_aware arm (sweeps).",
        )
        parser.add_argument(
            "--max-steps", type=int, default=300_000, help="Step budget."
        )
        parser.add_argument(
            "--job-id", default="dev", help="Results subdirectory name."
        )
        parser.add_argument(
            "--compile",
            action="store_true",
            help="Wrap the critic update in torch.compile.",
        )
        parser.add_argument(
            "--device", default="cuda", help="Torch device string."
        )
        args = parser.parse_args(argv)

        arms = []
        for name in args.arms:
            lam, shaping_coef = ARM_COEFFICIENTS[name]
            if name == "failure_aware" and args.lam is not None:
                lam = args.lam
            arms.append((lam, shaping_coef))

        return cls(
            task=args.task,
            seeds=tuple(args.seeds),
            arms=tuple(arms),
            max_steps=args.max_steps,
            job_id=args.job_id,
            compile_update=args.compile,
            device=args.device,
        )
