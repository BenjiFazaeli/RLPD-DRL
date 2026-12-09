"""Measures training throughput for the agent-batched learner.

Times full UTD updates per second across agent counts on synthetic data
so the run matrix of ``docs/implementation_spec.md`` section 9 can be
sized to the available GPU budget. No environment or dataset is needed.
"""

import argparse
import time

import numpy as np
import torch

from rlpd_fa import config, learner, types


class _ZeroRisk:
    """A RiskModel stand-in that predicts zero risk and learns nothing."""

    def prob(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """Returns zeros of shape [S, N]."""
        return torch.zeros(obs.shape[0], obs.shape[1], device=obs.device)

    def update(self, batch: types.Batch) -> dict[str, float]:
        """Does nothing and reports nothing."""
        del batch
        return {}


def _random_batch(
    num_agents: int, rows: int, obs_dim: int, act_dim: int, device
) -> types.Batch:
    """Builds a synthetic batch of the given shape."""

    def randf(*shape: int) -> torch.Tensor:
        return torch.rand(*shape, device=device)

    return {
        "observations": randf(num_agents, rows, obs_dim),
        "actions": randf(num_agents, rows, act_dim) * 2 - 1,
        "rewards": randf(num_agents, rows),
        "masks": torch.ones(num_agents, rows, device=device),
        "next_observations": randf(num_agents, rows, obs_dim),
        "fail_onset": torch.zeros(num_agents, rows, device=device),
        "fail_labels": torch.zeros(num_agents, rows, device=device),
        "label_valid": torch.zeros(num_agents, rows, device=device),
    }


def main() -> None:
    """Runs the throughput benchmark and prints a summary table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agents", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--obs-dim", type=int, default=29)
    parser.add_argument("--act-dim", type=int, default=8)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = parser.parse_args()

    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"device {args.device}")
    print("agents  updates_per_s  env_steps_per_s_equiv")
    for num_agents in args.agents:
        seeds = tuple(range(num_agents))
        cfg = config.TrainConfig(
            task="antmaze-umaze-v2",
            seeds=seeds,
            arms=((0.0, 0.0),),
            device=args.device,
        )
        agent = learner.RLPDLearner(
            cfg, args.obs_dim, args.act_dim, _ZeroRisk()
        )
        batch = _random_batch(
            num_agents,
            cfg.utd_ratio * cfg.batch_size,
            args.obs_dim,
            args.act_dim,
            torch.device(args.device),
        )
        agent.update(batch)
        if args.device.startswith("cuda"):
            torch.cuda.synchronize()
        start = time.monotonic()
        for _ in range(args.iters):
            agent.update(batch)
        if args.device.startswith("cuda"):
            torch.cuda.synchronize()
        elapsed = time.monotonic() - start
        per_s = args.iters / elapsed
        print(f"{num_agents:6d}  {per_s:13.2f}  {per_s:21.2f}")
        mem = np.nan
        if args.device.startswith("cuda"):
            mem = torch.cuda.max_memory_allocated() / 2**30
            print(f"        peak_gpu_mem_gib {mem:.2f}")


if __name__ == "__main__":
    main()
