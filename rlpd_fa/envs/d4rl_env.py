"""D4RL and Adroit environment adapter with failure-event info.

Wraps gym environments the way
``reference/upstream_jax/rlpd/wrappers/__init__.py`` does (single
precision, seeding, actions rescaled to [-1, 1], clipped), converts the
legacy done flag into (terminated, truncated) using the
``TimeLimit.truncated`` info key the reference also checks, and adds the
bools ``success``, ``failed``, and ``fail_onset`` to step info. Failure
events never terminate episodes (``docs/implementation_spec.md``
section 5). The same adapter serves the optional Adroit pen-binary-v0
task, whose observation-based failure predicate needs nothing beyond
the wrapped environment; only registration (``import mj_envs`` instead
of ``import d4rl``) and the success flag differ.
"""

import numpy as np

from rlpd_fa.envs import failure_events


class D4RLEnvAdapter:
    """EnvAdapter over a wrapped D4RL gym environment.

    Attributes:
        observation_dim: Observation size.
        action_dim: Action size.
    """

    def __init__(self, task: str, seed: int):
        """Creates and wraps the task environment.

        Args:
            task: D4RL environment name, e.g. "antmaze-umaze-v2".
            seed: Seed for the environment and its spaces.
        """
        import gym

        env = gym.make(task)
        env = gym.wrappers.RescaleAction(env, -1.0, 1.0)
        env = gym.wrappers.ClipAction(env)
        env.seed(seed)
        env.observation_space.seed(seed)
        env.action_space.seed(seed)
        self._env = env
        self._failed_fn = failure_events.failed_state_fn(task)
        self._prev_failed = False
        self.observation_dim = int(env.observation_space.shape[0])
        self.action_dim = int(env.action_space.shape[0])

    def reset(self, seed: int | None = None) -> np.ndarray:
        """Resets the environment.

        The d4rl maze reset path is not exactly reproducible even with
        the environment, numpy global, and python random seeds all
        fixed; seeding here controls the spaces and the downstream
        noise streams, and run reproducibility comes from the seeded
        learner, buffers, and action streams, as in the reference.

        Args:
            seed: Optional seed applied before resetting.

        Returns:
            The initial observation, a float array of shape [obs_dim].
        """
        if seed is not None:
            self._env.seed(seed)
        obs = self._env.reset()
        self._prev_failed = bool(self._failed_fn(obs))
        return np.asarray(obs, dtype=np.float32)

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Advances the environment by one action.

        Success means the task's ``goal_achieved`` info flag where the
        environment provides one (the Adroit tasks), and otherwise that
        the sparse AntMaze reward fired on this step.

        Args:
            action: Float array of shape [act_dim], in [-1, 1].

        Returns:
            A tuple (obs, reward, terminated, truncated, info) with the
            failure bools required by the EnvAdapter protocol.
        """
        obs, reward, done, info = self._env.step(action)
        truncated = bool(info.get("TimeLimit.truncated", False))
        terminated = bool(done) and not truncated
        failed = bool(self._failed_fn(obs))
        info = dict(info)
        info["success"] = bool(info.get("goal_achieved", reward > 0.5))
        info["failed"] = failed
        info["fail_onset"] = failed and not self._prev_failed
        self._prev_failed = failed
        return (
            np.asarray(obs, dtype=np.float32),
            float(reward),
            terminated,
            truncated,
            info,
        )

    def normalized_score(self, undiscounted: float) -> float:
        """Returns the D4RL normalized score of a return.

        Args:
            undiscounted: Mean evaluation return.

        Returns:
            ``env.get_normalized_score(undiscounted)``, or NaN for tasks
            without a D4RL reference score (pen-binary-v0 comes from
            mj_envs, so its results report raw returns and success
            rates).
        """
        score_fn = getattr(self._env, "get_normalized_score", None)
        if score_fn is None:
            return float("nan")
        return float(score_fn(undiscounted))

    @property
    def unwrapped(self):
        """Returns the raw gym environment for state inspection."""
        return self._env.unwrapped


def make_env(task: str, seed: int) -> D4RLEnvAdapter:
    """Builds a seeded adapter for the task.

    Args:
        task: D4RL environment name, or an Adroit name such as
            "pen-binary-v0" registered by the mj_envs fork that
            ``scripts/setup_env.sh`` installs.
        seed: Environment seed (evaluation environments pass seed + 42).

    Returns:
        A ready-to-use adapter.
    """
    if task.startswith("pen"):
        import mj_envs  # noqa: F401  (registers the Adroit tasks)
    else:
        import d4rl  # noqa: F401  (registers the environments with gym)

    return D4RLEnvAdapter(task, seed)
