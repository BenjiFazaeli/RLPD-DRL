"""Feasibility measurements for the Adroit benchmark candidates.

Runs the study of ``docs/implementation_spec.md`` section 5 on one Adroit
task: ordinary MuJoCo stepping through gymnasium-robotics, batched MuJoCo
Warp stepping on the GPU, observation transfer into PyTorch with a small
forward and backward pass, seeding checks, and throughput numbers. Every
stage is wrapped so an unsupported feature is recorded as a finding
rather than crashing the study; the JSON output feeds
``docs/feasibility.md``.
"""

import argparse
import json
import platform
import time
import traceback

import numpy as np
import torch

_TASKS = {
    "door": "AdroitHandDoor-v1",
    "relocate": "AdroitHandRelocate-v1",
    "pen": "AdroitHandPen-v1",
}


def _versions() -> dict:
    """Collects hardware and software identifiers."""
    import gymnasium
    import gymnasium_robotics
    import mujoco

    out = {
        "hostname": platform.node(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "mujoco": mujoco.__version__,
        "gymnasium": gymnasium.__version__,
        "gymnasium_robotics": gymnasium_robotics.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    try:
        import mujoco_warp
        import warp

        out["warp_lang"] = warp.config.version
        out["mujoco_warp"] = getattr(mujoco_warp, "__version__", "unknown")
    except Exception as error:  # noqa: BLE001
        out["mujoco_warp_import_error"] = repr(error)
    if torch.cuda.is_available():
        out["gpu"] = torch.cuda.get_device_name(0)
    return out


def _make_env(task: str):
    """Creates one gymnasium-robotics Adroit environment."""
    import gymnasium
    import gymnasium_robotics

    gymnasium.register_envs(gymnasium_robotics)
    return gymnasium.make(_TASKS[task])


def _cpu_stage(task: str, num_envs: int, steps: int) -> dict:
    """Measures ordinary MuJoCo stepping and checks signals and seeding.

    Args:
        task: Adroit task key (door, relocate, or pen).
        num_envs: Environments in the synchronous vector.
        steps: Steps to time.

    Returns:
        Findings and throughput for the CPU candidate.
    """
    import gymnasium

    result: dict = {"stage": "cpu_mujoco", "num_envs": num_envs}
    env = _make_env(task)
    obs_a, _ = env.reset(seed=3)
    obs_b, _ = env.reset(seed=3)
    result["seeded_reset_reproducible"] = bool(np.allclose(obs_a, obs_b))
    _, _, _, _, info = env.step(env.action_space.sample())
    result["obs_dim"] = int(np.asarray(obs_a).shape[0])
    result["act_dim"] = int(env.action_space.shape[0])
    result["info_keys"] = sorted(info.keys())
    env.close()

    vec = gymnasium.vector.SyncVectorEnv(
        [lambda: _make_env(task) for _ in range(num_envs)]
    )
    vec.reset(seed=5)
    actions = np.stack(
        [vec.single_action_space.sample() for _ in range(num_envs)]
    )
    start = time.monotonic()
    for _ in range(steps):
        vec.step(actions)
    elapsed = time.monotonic() - start
    vec.close()
    result["env_steps_per_s"] = num_envs * steps / elapsed
    return result


def _warp_stage(task: str, num_worlds: int, steps: int) -> dict:
    """Measures batched MuJoCo Warp stepping and torch interop.

    Args:
        task: Adroit task key.
        num_worlds: Parallel worlds to simulate.
        steps: Steps to time.

    Returns:
        Findings and throughput for the MuJoCo Warp candidate.
    """
    import mujoco
    import mujoco_warp
    import warp as wp

    result: dict = {"stage": "mujoco_warp", "num_worlds": num_worlds}
    env = _make_env(task)
    mjm = env.unwrapped.model
    mjd = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, mjd)
    wp.init()
    model = mujoco_warp.put_model(mjm)
    data = mujoco_warp.put_data(mjm, mjd, nworld=num_worlds)
    mujoco_warp.step(model, data)
    wp.synchronize()
    start = time.monotonic()
    for _ in range(steps):
        mujoco_warp.step(model, data)
    wp.synchronize()
    elapsed = time.monotonic() - start
    result["env_steps_per_s"] = num_worlds * steps / elapsed

    qpos = wp.to_torch(data.qpos)
    result["qpos_shape"] = list(qpos.shape)
    result["qpos_device"] = str(qpos.device)
    features = qpos.reshape(num_worlds, -1).float()
    net = torch.nn.Sequential(
        torch.nn.Linear(features.shape[1], 64),
        torch.nn.ReLU(),
        torch.nn.Linear(64, 1),
    ).to(features.device)
    loss = net(features).mean()
    loss.backward()
    grad = next(net.parameters()).grad
    result["torch_backward_finite"] = bool(
        grad is not None and torch.isfinite(grad).all()
    )
    env.close()
    return result


def main() -> None:
    """Runs all stages and writes the JSON report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=sorted(_TASKS), default="door")
    parser.add_argument("--cpu-envs", type=int, default=8)
    parser.add_argument("--cpu-steps", type=int, default=500)
    parser.add_argument(
        "--worlds", type=int, nargs="+", default=[256, 1024, 4096]
    )
    parser.add_argument("--warp-steps", type=int, default=500)
    parser.add_argument("--output", default="feasibility_results.json")
    args = parser.parse_args()

    report: dict = {"task": args.task, "versions": _versions(), "stages": []}

    def run_stage(fn, *fn_args) -> None:
        """Runs one stage, recording errors instead of crashing."""
        try:
            report["stages"].append(fn(*fn_args))
        except Exception as error:  # noqa: BLE001
            report["stages"].append(
                {
                    "stage": fn.__name__,
                    "args": [str(a) for a in fn_args],
                    "error": repr(error),
                    "traceback": traceback.format_exc(limit=8),
                }
            )

    run_stage(_cpu_stage, args.task, args.cpu_envs, args.cpu_steps)
    for worlds in args.worlds:
        run_stage(_warp_stage, args.task, worlds, args.warp_steps)

    with open(args.output, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
