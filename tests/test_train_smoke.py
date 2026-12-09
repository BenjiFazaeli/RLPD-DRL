"""A short end-of-pipe training run on a random dummy environment."""

import csv
import os

import numpy as np
import torch

from rlpd_fa import config, learner, train, types


class _DummyEnv:
    """An EnvAdapter with random observations and fixed-length episodes."""

    def __init__(self, seed: int):
        """Creates the environment.

        Args:
            seed: Seed for the observation stream.
        """
        self._rng = np.random.default_rng(seed)
        self._steps = 0

    def reset(self, seed: int | None = None) -> np.ndarray:
        """Starts a new episode."""
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._steps = 0
        return self._rng.standard_normal(3).astype(np.float32)

    def step(self, action: np.ndarray):
        """Steps with a random next observation and a bounded reward."""
        self._steps += 1
        obs = self._rng.standard_normal(3).astype(np.float32)
        reward = float(-np.abs(action).sum())
        truncated = self._steps >= 15
        info = {"success": False, "failed": False, "fail_onset": False}
        return obs, reward, False, truncated, info


class _ZeroRisk:
    """A RiskModel stand-in that predicts zero risk and learns nothing."""

    def prob(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """Returns zeros of shape [S, N]."""
        return torch.zeros(obs.shape[0], obs.shape[1], device=obs.device)

    def update(self, batch: types.Batch) -> dict[str, float]:
        """Does nothing and reports nothing."""
        del batch
        return {}


def _label_fn(failed_cur, failed_next, terminated, horizon):
    """Returns all-negative, all-valid labels of episode length."""
    del failed_next, terminated, horizon
    size = len(failed_cur)
    return (
        np.zeros(size, dtype=np.float32),
        np.ones(size, dtype=np.float32),
    )


def _offline(num_rows: int) -> types.OfflineData:
    """Builds a random offline dataset."""
    rng = np.random.default_rng(0)
    vec3 = rng.standard_normal((num_rows, 3)).astype(np.float32)
    vec2 = rng.uniform(-1, 1, (num_rows, 2)).astype(np.float32)
    scalars = rng.standard_normal(num_rows).astype(np.float32)
    return types.OfflineData(
        observations=vec3,
        actions=vec2,
        rewards=scalars,
        masks=np.ones(num_rows, dtype=np.float32),
        next_observations=vec3.copy(),
        fail_onset=np.zeros(num_rows, dtype=np.float32),
        fail_labels=np.zeros(num_rows, dtype=np.float32),
        label_valid=np.ones(num_rows, dtype=np.float32),
        failed_cur=np.zeros(num_rows, dtype=bool),
        failed_next=np.zeros(num_rows, dtype=bool),
        episode_ends=np.zeros(num_rows, dtype=bool),
        terminals=np.zeros(num_rows, dtype=bool),
    )


def test_training_loop_completes_and_logs(tmp_path):
    """The loop runs to the budget and writes both flushed CSV logs."""
    cfg = config.TrainConfig(
        task="dummy-v0",
        seeds=(0,),
        arms=((0.0, 0.0), (0.3, 0.0)),
        max_steps=60,
        start_training=20,
        utd_ratio=2,
        batch_size=8,
        eval_interval=40,
        log_interval=10,
        eval_episodes=1,
        final_eval_episodes=1,
        hidden_dims=(16, 16),
        num_qs=2,
        num_min_qs=2,
        horizon=5,
        device="cpu",
        results_dir=str(tmp_path),
    )
    torch.manual_seed(0)
    agent = learner.RLPDLearner(cfg, 3, 2, _ZeroRisk())
    envs = [_DummyEnv(seed=i) for i in range(2)]
    eval_envs = [_DummyEnv(seed=100 + i) for i in range(2)]
    train.train(cfg, agent, envs, eval_envs, _offline(50), _label_fn)

    out = os.path.join(str(tmp_path), cfg.job_id)
    with open(os.path.join(out, "eval.csv")) as f:
        eval_rows = list(csv.DictReader(f))
    with open(os.path.join(out, "train.csv")) as f:
        train_rows = list(csv.DictReader(f))
    # One periodic evaluation at step 40 and one final, for two agents.
    assert len(eval_rows) == 4
    assert eval_rows[0]["task"] == "dummy-v0"
    assert len(train_rows) > 0
    assert np.isfinite(float(train_rows[-1]["critic_loss"]))
