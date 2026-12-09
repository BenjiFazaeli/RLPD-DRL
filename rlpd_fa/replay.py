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

# Batch keys stored per transition, with per-key trailing shapes filled
# in at construction time.
_SCALAR_KEYS = ("rewards", "masks", "fail_onset", "fail_labels", "label_valid")


class OnlineReplay:
    """A per-agent ring buffer over S independent online streams.

    Rows store observations, actions, rewards, masks, next_observations,
    fail_onset, fail_labels, and label_valid; labels stay invalid until
    an episode ends and ``set_labels`` writes them. All agents insert one
    row per environment step, so every agent shares the same ring
    position.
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
            seed: Base seed; agent i samples from a stream seeded with
                seed + i.
        """
        self._capacity = capacity
        self._size = 0
        self._insert_index = 0
        self._data: dict[str, np.ndarray] = {
            "observations": np.empty(
                (num_agents, capacity, obs_dim), dtype=np.float32
            ),
            "actions": np.empty(
                (num_agents, capacity, act_dim), dtype=np.float32
            ),
            "next_observations": np.empty(
                (num_agents, capacity, obs_dim), dtype=np.float32
            ),
        }
        for key in _SCALAR_KEYS:
            self._data[key] = np.empty((num_agents, capacity), dtype=np.float32)
        self._rngs = [
            np.random.default_rng(seed + i) for i in range(num_agents)
        ]

    def __len__(self) -> int:
        """Returns the number of filled rows per agent."""
        return self._size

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
        slot = self._insert_index
        for key, array in self._data.items():
            array[:, slot] = rows[key]
        self._insert_index = (slot + 1) % self._capacity
        self._size = min(self._size + 1, self._capacity)
        return np.full(len(self._rngs), slot, dtype=np.int64)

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
        self._data["fail_labels"][agent, slots] = labels
        self._data["label_valid"][agent, slots] = valid

    def sample(self, num_rows: int) -> dict[str, np.ndarray]:
        """Samples rows uniformly with replacement, per agent.

        Args:
            num_rows: Rows N to draw per agent.

        Returns:
            Arrays of shape [S, N, ...] with the Batch keys.
        """
        if self._size == 0:
            raise ValueError("Cannot sample from an empty buffer.")
        indices = np.stack(
            [rng.integers(self._size, size=num_rows) for rng in self._rngs]
        )
        agent_idx = np.arange(len(self._rngs))[:, None]
        return {
            key: array[agent_idx, indices] for key, array in self._data.items()
        }


class OfflineSampler:
    """Uniform per-agent sampling from a shared offline dataset."""

    def __init__(self, data: types.OfflineData, seed: int):
        """Wraps the dataset with seeded per-agent sampling streams.

        Args:
            data: The loaded offline transitions.
            seed: Base seed; agent i samples from a stream seeded with
                seed + i. Streams are created lazily on first sample.
        """
        self._data = data
        self._seed = seed
        self._rngs: list[np.random.Generator] = []

    def sample(self, num_agents: int, num_rows: int) -> dict[str, np.ndarray]:
        """Samples rows uniformly with replacement for each agent.

        Args:
            num_agents: Agent count S.
            num_rows: Rows N to draw per agent.

        Returns:
            Arrays of shape [S, N, ...] with the Batch keys.
        """
        if len(self._rngs) != num_agents:
            self._rngs = [
                np.random.default_rng(self._seed + i) for i in range(num_agents)
            ]
        total = len(self._data.rewards)
        indices = np.stack(
            [rng.integers(total, size=num_rows) for rng in self._rngs]
        )
        batch = {}
        for key in types.Batch.__annotations__:
            source = getattr(self._data, key)
            batch[key] = source[indices].astype(np.float32)
        return batch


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
    and per-agent shaping are applied. Shifts and shaping change only the
    sampled copy, never the stored rows.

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
    if num_rows % 2 != 0:
        raise ValueError("num_rows must be even to interleave halves.")
    half = num_rows // 2
    num_agents = shaping_coefs.shape[0]
    offline_rows = offline.sample(num_agents, half)
    online_rows = online.sample(half)
    batch: dict[str, torch.Tensor] = {}
    for key in types.Batch.__annotations__:
        off = offline_rows[key]
        on = online_rows[key]
        merged = np.empty(
            (num_agents, num_rows, *off.shape[2:]), dtype=np.float32
        )
        merged[:, 0::2] = off
        merged[:, 1::2] = on
        batch[key] = torch.as_tensor(merged, device=device)
    rewards = batch["rewards"] + reward_shift
    rewards = rewards - shaping_coefs.to(device)[:, None] * batch["fail_onset"]
    batch["rewards"] = rewards
    return batch  # type: ignore[return-value]
