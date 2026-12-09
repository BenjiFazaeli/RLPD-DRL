"""Per-agent replay storage and offline/online mixed sampling.

Sampling mirrors the reference ``combine`` in
``reference/upstream_jax/train_finetuning.py``: each 256-row mini-batch
holds 128 offline rows at even indices and 128 online rows at odd
indices, and AntMaze rewards are shifted by -1 at sampling time. Reward
shaping ``reward' = reward - shaping_coef * fail_onset`` is also applied
at sampling time, per ``docs/implementation_spec.md`` section 7.
"""

import numpy as np
import torch

from rlpd_fa import types


class OnlineReplay:
    """A per-agent ring buffer over S independent online streams.

    Rows store observations, actions, rewards, masks, next_observations,
    fail_onset, fail_labels, and label_valid; labels stay invalid until
    an episode ends and ``set_labels`` writes them.
    """

    def __init__(
        self,
        num_agents: int,
        capacity: int,
        obs_dim: int,
        act_dim: int,
        seed: int,
    ):
        """Preallocates storage for S agents.

        Args:
            num_agents: Agent count S.
            capacity: Rows per agent.
            obs_dim: Observation size.
            act_dim: Action size.
            seed: Seed for the buffer's sampling stream.
        """
        raise NotImplementedError

    def insert(self, rows: dict[str, np.ndarray]) -> np.ndarray:
        """Inserts one transition per agent.

        Args:
            rows: Arrays of shape [S, ...] holding one transition per
                agent with the Batch keys; fail_labels and label_valid
                may be zero placeholders.

        Returns:
            Int array of shape [S] with the slot index each agent's row
            landed in, for later ``set_labels`` writes.
        """
        raise NotImplementedError

    def set_labels(
        self,
        agent: int,
        slots: np.ndarray,
        labels: np.ndarray,
        valid: np.ndarray,
    ) -> None:
        """Writes finished-episode labels into stored rows.

        Args:
            agent: Agent index in [0, S).
            slots: Int array of slot indices returned by ``insert``.
            labels: Float array of labels matching ``slots``.
            valid: Float array of validity flags matching ``slots``.
        """
        raise NotImplementedError

    def sample(self, num_rows: int) -> dict[str, np.ndarray]:
        """Samples rows uniformly with replacement, per agent.

        Args:
            num_rows: Rows N to draw per agent.

        Returns:
            Arrays of shape [S, N, ...] with the Batch keys.
        """
        raise NotImplementedError


class OfflineSampler:
    """Uniform per-agent sampling from a shared offline dataset."""

    def __init__(self, data: types.OfflineData, seed: int):
        """Wraps the dataset with a seeded sampling stream.

        Args:
            data: The loaded offline transitions.
            seed: Seed for the sampling stream.
        """
        raise NotImplementedError

    def sample(self, num_agents: int, num_rows: int) -> dict[str, np.ndarray]:
        """Samples rows uniformly with replacement for each agent.

        Args:
            num_agents: Agent count S.
            num_rows: Rows N to draw per agent.

        Returns:
            Arrays of shape [S, N, ...] with the Batch keys.
        """
        raise NotImplementedError


def mixed_sample(
    offline: OfflineSampler,
    online: OnlineReplay,
    num_rows: int,
    reward_shift: float,
    shaping_coefs: torch.Tensor,
    device: torch.device,
) -> types.Batch:
    """Builds a device batch of interleaved offline and online rows.

    Mirrors ``combine`` in
    ``reference/upstream_jax/train_finetuning.py``: offline rows land at
    even indices and online rows at odd indices, then the reward shift
    and per-agent shaping are applied.

    Args:
        offline: The offline sampler.
        online: The online replay buffer.
        num_rows: Total rows N per agent (half offline, half online).
        reward_shift: Scalar added to every reward (-1 on AntMaze).
        shaping_coefs: Float tensor of shape [S]; per-agent
            shaping_coef applied as reward - coef * fail_onset.
        device: Target device for the batch tensors.

    Returns:
        A Batch of tensors of shape [S, N, ...] on the device.
    """
    raise NotImplementedError
