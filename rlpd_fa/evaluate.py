"""Policy evaluation with deterministic actions.

Mirrors ``reference/upstream_jax/rlpd/evaluation.py``: episodes run with
mode actions, and results add success and failure rates per
``docs/implementation_spec.md`` section 8. All agents are evaluated in
lockstep; an agent that has finished its episodes keeps stepping a
throwaway episode until the slowest agent finishes, which wastes a
little compute but keeps the batched actor call simple.
"""

import numpy as np

from rlpd_fa import learner as learner_module
from rlpd_fa import types


def evaluate(
    learner: learner_module.RLPDLearner,
    envs: list[types.EnvAdapter],
    num_episodes: int,
) -> dict[str, list[float]]:
    """Evaluates every agent on its own environment.

    An episode counts as a success if any step reports ``success`` and
    as failed if any step reports ``failed``.

    Args:
        learner: The trained learner providing mode actions.
        envs: One evaluation environment per agent, seeded with
            seed + 42 as in the reference.
        num_episodes: Episodes per agent.

    Returns:
        Per-agent lists keyed by metric: return, length, success_rate,
        and failure_rate.
    """
    num_agents = len(envs)
    obs = np.stack([env.reset() for env in envs])
    done_counts = [0] * num_agents
    ep_return = np.zeros(num_agents)
    ep_length = np.zeros(num_agents, dtype=np.int64)
    ep_success = np.zeros(num_agents, dtype=bool)
    ep_failed = np.zeros(num_agents, dtype=bool)
    returns: list[list[float]] = [[] for _ in range(num_agents)]
    lengths: list[list[float]] = [[] for _ in range(num_agents)]
    successes: list[list[float]] = [[] for _ in range(num_agents)]
    failures: list[list[float]] = [[] for _ in range(num_agents)]

    while min(done_counts) < num_episodes:
        actions = learner.act(obs, evaluate=True)
        for i, env in enumerate(envs):
            next_obs, reward, terminated, truncated, info = env.step(actions[i])
            ep_return[i] += reward
            ep_length[i] += 1
            ep_success[i] |= bool(info["success"])
            ep_failed[i] |= bool(info["failed"])
            if terminated or truncated:
                if done_counts[i] < num_episodes:
                    returns[i].append(float(ep_return[i]))
                    lengths[i].append(float(ep_length[i]))
                    successes[i].append(float(ep_success[i]))
                    failures[i].append(float(ep_failed[i]))
                done_counts[i] += 1
                ep_return[i] = 0.0
                ep_length[i] = 0
                ep_success[i] = False
                ep_failed[i] = False
                next_obs = env.reset()
            obs[i] = next_obs

    return {
        "return": [float(np.mean(r)) for r in returns],
        "length": [float(np.mean(ls)) for ls in lengths],
        "success_rate": [float(np.mean(s)) for s in successes],
        "failure_rate": [float(np.mean(f)) for f in failures],
    }
