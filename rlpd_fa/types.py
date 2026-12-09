"""Frozen interfaces shared by every work package.

This module is the code form of the contract in
``docs/implementation_spec.md`` section 7. Changes here are proposed in
writing first and applied by agreement.

Shape conventions used throughout the project: S is the number of agents
trained in lockstep (seeds x arms), E the number of critic ensemble
members, N the number of rows in a batch, and T the number of transitions
in an offline dataset.

Label semantics for a transition t whose state s_t is not failed:

- label 1 if a failed state ``s_{t+k}``, ``1 <= k <= H``, is reached in
  the same episode;
- label 0 if not, and either the whole window was observed or the episode
  truly terminated first;
- ``label_valid = 0`` if ``s_t`` is already failed, or if the episode was
  truncated before the window closed with no failure.

Online rows keep ``label_valid = 0`` until their episode ends and labels
are written.

Actor loss per agent (mean over rows):
``alpha * log_pi - Q_mean(s, a_pi) + lam * kappa * prob(s, a_pi)``, where
``kappa = stop_grad(mean |Q_mean(s, a_pi)|)``. With ``lam = 0`` the loss
and its gradients must reproduce the baseline exactly. Reward shaping is
``reward' = reward - shaping_coef * fail_onset``, applied at sampling
time.
"""

import dataclasses
from typing import Protocol, TypedDict

import numpy as np
import torch


class Batch(TypedDict):
    """A sampled training batch of tensors on the compute device.

    Rows interleave offline and online transitions as in the reference
    ``combine``: offline rows at even indices, online rows at odd indices
    (see ``docs/upstream_spec.md`` section 5).

    Attributes:
        observations: Float tensor of shape [S, N, obs_dim].
        actions: Float tensor of shape [S, N, act_dim], in [-1, 1].
        rewards: Float tensor of shape [S, N].
        masks: Float tensor of shape [S, N]; 0.0 only on true
            termination, 1.0 otherwise (time-limit truncation bootstraps).
        next_observations: Float tensor of shape [S, N, obs_dim].
        fail_onset: Float tensor of shape [S, N]; 1.0 where the
            transition enters a failed state, else 0.0.
        fail_labels: Float tensor of shape [S, N]; the failure label
            defined in the module docstring.
        label_valid: Float tensor of shape [S, N]; 1.0 where fail_labels
            is usable for supervision, else 0.0.
    """

    observations: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    masks: torch.Tensor
    next_observations: torch.Tensor
    fail_onset: torch.Tensor
    fail_labels: torch.Tensor
    label_valid: torch.Tensor


@dataclasses.dataclass
class OfflineData:
    """An offline dataset of T transitions as numpy arrays.

    Attributes:
        observations: Float array of shape [T, obs_dim].
        actions: Float array of shape [T, act_dim], clipped to
            [-(1 - 1e-5), 1 - 1e-5] as in the reference loaders.
        rewards: Float array of shape [T].
        masks: Float array of shape [T]; 0.0 only on true termination.
        next_observations: Float array of shape [T, obs_dim].
        fail_onset: Float array of shape [T]; 1.0 where the transition
            enters a failed state.
        fail_labels: Float array of shape [T]; labels per the module
            docstring.
        label_valid: Float array of shape [T]; 1.0 where fail_labels is
            usable for supervision.
        failed_cur: Bool array of shape [T]; the current state is failed.
        failed_next: Bool array of shape [T]; the next state is failed.
        episode_ends: Bool array of shape [T]; this transition is the
            last one of its episode (boundary or dataset end).
        terminals: Bool array of shape [T]; the episode truly terminated
            at this transition (not a time limit).
    """

    observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    masks: np.ndarray
    next_observations: np.ndarray
    fail_onset: np.ndarray
    fail_labels: np.ndarray
    label_valid: np.ndarray
    failed_cur: np.ndarray
    failed_next: np.ndarray
    episode_ends: np.ndarray
    terminals: np.ndarray


class EnvAdapter(Protocol):
    """The environment interface every task adapter implements.

    Adapters wrap a task environment with actions rescaled to [-1, 1] and
    single-precision observations, and augment step info with failure
    flags. Failure events never terminate episodes.
    """

    def reset(self, seed: int | None = None) -> np.ndarray:
        """Resets the environment.

        Args:
            seed: Optional seed applied to the underlying environment and
                its spaces before resetting.

        Returns:
            The initial observation, a float array of shape [obs_dim].
        """
        ...

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Advances the environment by one action.

        Args:
            action: Float array of shape [act_dim], in [-1, 1].

        Returns:
            A tuple (obs, reward, terminated, truncated, info). info
            always contains the bools ``success``, ``failed`` (the next
            state is failed), and ``fail_onset`` (this transition enters
            a failed state).
        """
        ...


class RiskModel(Protocol):
    """A batched failure-probability model over S agents.

    Implementations must make ``prob`` differentiable with respect to the
    action input while creating no gradients on the model's own
    parameters, so the actor can descend through it without optimizer
    cross-talk.
    """

    def prob(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """Predicts failure probabilities.

        Args:
            obs: Float tensor of shape [S, N, obs_dim].
            act: Float tensor of shape [S, N, act_dim]; gradients must
                flow to this input.

        Returns:
            Float tensor of shape [S, N] with probabilities in [0, 1],
            carrying no gradients for the model's own parameters.
        """
        ...

    def update(self, batch: Batch) -> dict[str, float]:
        """Runs one supervised step on the batch's valid rows.

        Args:
            batch: A sampled training batch; only rows with
                ``label_valid == 1`` contribute to the loss.

        Returns:
            Scalar diagnostics such as prediction loss and base rate,
            keyed by metric name.
        """
        ...
