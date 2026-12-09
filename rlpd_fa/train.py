"""Training entry point for one job of agent-batched RLPD runs.

Reproduces the loop of
``reference/upstream_jax/train_finetuning.py``: random actions for the
first ``start_training`` steps, one UTD update per environment step
afterwards, periodic evaluation, and CSV logs under
``$RLPD_RESULTS_DIR/<job_id>/`` flushed after every write
(``docs/implementation_spec.md`` section 8). The loop itself is
benchmark-agnostic and takes its environments, offline data, risk model,
and label function as arguments, so components owned by other issues can
be plugged in as they land.
"""

import csv
import os
import time
from collections.abc import Callable

import numpy as np
import torch

from rlpd_fa import config, replay, types
from rlpd_fa import evaluate as evaluate_module
from rlpd_fa import learner as learner_module

LabelFn = Callable[
    [np.ndarray, np.ndarray, bool, int], tuple[np.ndarray, np.ndarray]
]


_EVAL_FIELDS = (
    "job_id",
    "task",
    "agent",
    "seed",
    "arm",
    "lam",
    "shaping_coef",
    "env_step",
    "return",
    "normalized_score",
    "success_rate",
    "failure_rate",
    "wall_s",
)


class _CsvLogger:
    """A CSV writer that flushes after every row."""

    def __init__(self, path: str, fields: tuple[str, ...]):
        """Opens the file and writes the header.

        Args:
            path: Output file path.
            fields: Column names.
        """
        self._file = open(path, "w", newline="")
        self._writer = csv.DictWriter(self._file, fieldnames=fields)
        self._writer.writeheader()
        self._file.flush()

    def write(self, row: dict) -> None:
        """Writes one row and flushes.

        Args:
            row: Column values keyed by field name.
        """
        self._writer.writerow(row)
        self._file.flush()

    def close(self) -> None:
        """Closes the file."""
        self._file.close()


class _EpisodeTracker:
    """Per-agent bookkeeping needed to label rows once episodes end."""

    def __init__(self, num_agents: int):
        """Creates empty per-agent step records.

        Args:
            num_agents: Agent count S.
        """
        self.slots: list[list[int]] = [[] for _ in range(num_agents)]
        self.failed_cur: list[list[bool]] = [[] for _ in range(num_agents)]
        self.failed_next: list[list[bool]] = [[] for _ in range(num_agents)]

    def record(
        self, agent: int, slot: int, failed_cur: bool, failed_next: bool
    ) -> None:
        """Appends one step of episode state for an agent."""
        self.slots[agent].append(slot)
        self.failed_cur[agent].append(failed_cur)
        self.failed_next[agent].append(failed_next)

    def finish(
        self,
        agent: int,
        terminated: bool,
        horizon: int,
        label_fn: LabelFn,
        buffer: replay.OnlineReplay,
    ) -> None:
        """Labels and writes back a finished episode, then clears it."""
        labels, valid = label_fn(
            np.asarray(self.failed_cur[agent]),
            np.asarray(self.failed_next[agent]),
            terminated,
            horizon,
        )
        buffer.set_labels(agent, np.asarray(self.slots[agent]), labels, valid)
        self.slots[agent].clear()
        self.failed_cur[agent].clear()
        self.failed_next[agent].clear()


def train(
    cfg: config.TrainConfig,
    learner: learner_module.RLPDLearner,
    envs: list[types.EnvAdapter],
    eval_envs: list[types.EnvAdapter],
    offline_data: types.OfflineData,
    label_fn: LabelFn,
) -> None:
    """Trains all agents of one job to the step budget.

    Args:
        cfg: The training configuration.
        learner: The agent-batched learner.
        envs: One training environment per agent.
        eval_envs: One evaluation environment per agent, seeded with
            seed + 42.
        offline_data: The annotated offline transitions.
        label_fn: Labels one finished episode; matches
            ``rlpd_fa.failure.labels.label_episode``.
    """
    num_agents = cfg.num_agents
    out_dir = os.path.join(cfg.results_dir, cfg.job_id)
    os.makedirs(out_dir, exist_ok=True)
    train_fields = (
        "job_id",
        "agent",
        "env_step",
        "critic_loss",
        "actor_loss",
        "temperature",
        "entropy",
        "q_mean",
        "risk_penalty",
        "pred_loss",
        "pred_auroc",
        "pred_auprc",
        "pred_brier",
        "pred_base_rate",
    )
    eval_log = _CsvLogger(os.path.join(out_dir, "eval.csv"), _EVAL_FIELDS)
    train_log = _CsvLogger(os.path.join(out_dir, "train.csv"), train_fields)
    start_time = time.monotonic()

    obs_dim = offline_data.observations.shape[1]
    act_dim = offline_data.actions.shape[1]
    online = replay.OnlineReplay(
        num_agents, cfg.max_steps, obs_dim, act_dim, seed=cfg.seeds[0]
    )
    offline = replay.OfflineSampler(offline_data, seed=cfg.seeds[0] + 1)
    tracker = _EpisodeTracker(num_agents)
    action_rngs = [
        np.random.default_rng(cfg.seeds[i % len(cfg.seeds)] + 1000 * i)
        for i in range(num_agents)
    ]

    obs = np.stack(
        [
            env.reset(seed=cfg.seeds[i % len(cfg.seeds)])
            for i, env in enumerate(envs)
        ]
    )

    def run_eval(step: int, episodes: int) -> None:
        """Evaluates all agents and writes one eval.csv row each."""
        results = evaluate_module.evaluate(learner, eval_envs, episodes)
        wall = time.monotonic() - start_time
        for i in range(num_agents):
            arm = i // len(cfg.seeds)
            eval_log.write(
                {
                    "job_id": cfg.job_id,
                    "task": cfg.task,
                    "agent": i,
                    "seed": cfg.seeds[i % len(cfg.seeds)],
                    "arm": arm,
                    "lam": cfg.arms[arm][0],
                    "shaping_coef": cfg.arms[arm][1],
                    "env_step": step,
                    "return": results["return"][i],
                    "normalized_score": _normalized_score(
                        envs[i], results["return"][i]
                    ),
                    "success_rate": results["success_rate"][i],
                    "failure_rate": results["failure_rate"][i],
                    "wall_s": wall,
                }
            )

    for step in range(cfg.max_steps + 1):
        if step < cfg.start_training:
            actions = np.stack(
                [rng.uniform(-1.0, 1.0, act_dim) for rng in action_rngs]
            ).astype(np.float32)
        else:
            actions = learner.act(obs)

        rows = {
            "observations": obs.copy(),
            "actions": actions,
            "rewards": np.zeros(num_agents, dtype=np.float32),
            "masks": np.ones(num_agents, dtype=np.float32),
            "next_observations": np.zeros_like(obs),
            "fail_onset": np.zeros(num_agents, dtype=np.float32),
            "fail_labels": np.zeros(num_agents, dtype=np.float32),
            "label_valid": np.zeros(num_agents, dtype=np.float32),
        }
        dones: list[tuple[int, bool]] = []
        failed_next = np.zeros(num_agents, dtype=bool)
        for i, env in enumerate(envs):
            next_obs, reward, terminated, truncated, info = env.step(actions[i])
            rows["rewards"][i] = reward
            # Only true termination stops bootstrapping; time-limit
            # truncation keeps mask 1 (docs/upstream_spec.md section 5).
            rows["masks"][i] = 0.0 if terminated else 1.0
            rows["next_observations"][i] = next_obs
            rows["fail_onset"][i] = float(info["fail_onset"])
            failed_next[i] = bool(info["failed"])
            obs[i] = next_obs
            if terminated or truncated:
                dones.append((i, terminated))
        slots = online.insert(rows)
        for i in range(num_agents):
            # The current state of step t is the next state of step
            # t - 1; reset states are assumed not failed.
            was_failed = (
                tracker.failed_next[i][-1] if tracker.failed_next[i] else False
            )
            tracker.record(i, int(slots[i]), was_failed, bool(failed_next[i]))
        for i, terminated in dones:
            tracker.finish(i, terminated, cfg.horizon, label_fn, online)
            obs[i] = envs[i].reset()

        if step >= cfg.start_training:
            batch = replay.mixed_sample(
                offline,
                online,
                cfg.utd_ratio * cfg.batch_size,
                cfg.reward_shift,
                learner.shaping_coefs,
                learner.device,
            )
            metrics = learner.update(batch)
            if step % cfg.log_interval == 0:
                for i in range(num_agents):
                    row = {"job_id": cfg.job_id, "agent": i, "env_step": step}
                    for key in train_fields[3:]:
                        value = metrics.get(key)
                        if value is None:
                            row[key] = float("nan")
                        else:
                            arr = np.asarray(value)
                            row[key] = float(arr[i]) if arr.ndim else float(arr)
                    train_log.write(row)

        if step > 0 and step % cfg.eval_interval == 0:
            run_eval(step, cfg.eval_episodes)

    run_eval(cfg.max_steps, cfg.final_eval_episodes)
    eval_log.close()
    train_log.close()


def _normalized_score(env: types.EnvAdapter, undiscounted: float) -> float:
    """Returns the benchmark normalized score, or NaN if unsupported.

    Args:
        env: The environment adapter.
        undiscounted: Mean evaluation return.

    Returns:
        100 times the benchmark normalized score when the adapter
        provides one, else NaN.
    """
    score_fn = getattr(env, "normalized_score", None)
    if score_fn is None:
        return float("nan")
    return 100.0 * float(score_fn(undiscounted))


class _ZeroRisk:
    """A RiskModel for pure baseline jobs; zero risk, no learning."""

    def prob(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """Returns zeros of shape [S, N]."""
        return torch.zeros(obs.shape[0], obs.shape[1], device=obs.device)

    def update(self, batch: types.Batch) -> dict[str, float]:
        """Does nothing and reports nothing."""
        del batch
        return {}


def _zero_labels(
    failed_cur: np.ndarray,
    failed_next: np.ndarray,
    terminated: bool,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns all-invalid labels for pure baseline jobs.

    Args:
        failed_cur: Bool array of shape [L].
        failed_next: Bool array of shape [L].
        terminated: Whether the episode truly terminated.
        horizon: Window length H.

    Returns:
        Zero labels and zero validity of shape [L].
    """
    del failed_next, terminated, horizon
    size = len(failed_cur)
    return (
        np.zeros(size, dtype=np.float32),
        np.zeros(size, dtype=np.float32),
    )


def run(cfg: config.TrainConfig) -> None:
    """Builds all components for a benchmark task and trains.

    A job whose arms are all (0, 0) is a pure baseline run and needs no
    failure machinery, so it uses a zero risk model and writes no
    labels; that keeps the port-validation canary independent of the
    predictor work.

    Args:
        cfg: The training configuration.
    """
    from rlpd_fa.data import offline as offline_module
    from rlpd_fa.envs import d4rl_env

    torch.manual_seed(cfg.seeds[0])
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    baseline_only = all(lam == 0.0 and coef == 0.0 for lam, coef in cfg.arms)
    offline_data = offline_module.load_offline(
        cfg.task, include_bc_data=cfg.include_bc_data
    )
    envs: list[types.EnvAdapter] = []
    eval_envs: list[types.EnvAdapter] = []
    for i in range(cfg.num_agents):
        seed = cfg.seeds[i % len(cfg.seeds)]
        envs.append(d4rl_env.make_env(cfg.task, seed))
        eval_envs.append(d4rl_env.make_env(cfg.task, seed + 42))
    obs_dim = offline_data.observations.shape[1]
    act_dim = offline_data.actions.shape[1]
    if baseline_only:
        risk_model: types.RiskModel = _ZeroRisk()
        label_fn: LabelFn = _zero_labels
    else:
        from rlpd_fa.failure import labels, predictor

        risk_model = predictor.BatchedRiskModel(
            cfg.num_agents,
            obs_dim,
            act_dim,
            cfg.hidden_dims,
            cfg.risk_lr,
            torch.device(cfg.device),
        )
        label_fn = labels.label_episode
    agent = learner_module.RLPDLearner(cfg, obs_dim, act_dim, risk_model)
    train(cfg, agent, envs, eval_envs, offline_data, label_fn)


def main() -> None:
    """Parses command-line arguments and runs the job."""
    run(config.TrainConfig.from_args())


if __name__ == "__main__":
    main()
