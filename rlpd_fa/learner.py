"""Agent-batched SAC learner matching the reference RLPD update.

Mirrors ``reference/upstream_jax/rlpd/agents/sac/sac_learner.py`` as
recorded in ``docs/upstream_spec.md``: per environment step the critic
updates on ``utd_ratio`` consecutive mini-batches with a fresh random
target subset and a Polyak update each time, then the actor and
temperature update once on the last mini-batch. The actor loss uses the
ensemble-mean Q plus the failure penalty
``lam * kappa * prob(s, a_pi)`` from ``docs/implementation_spec.md``
section 7; with ``lam = 0`` the penalty branch is skipped entirely, so
the loss and gradients equal the baseline exactly.

Per-agent losses are summed, so with elementwise Adam every agent's
parameters evolve exactly as they would in a solo run. Randomness comes
from the global torch generator; seed it once per process.
"""

import math

import numpy as np
import torch

from rlpd_fa import config, distributions, networks, types


class RLPDLearner:
    """S independent SAC agents trained in lockstep on stacked tensors.

    Every parameter carries a leading agent dimension (critics
    [S * E, ...]); per-agent losses are summed so plain Adam keeps the
    agents independent, per ``docs/implementation_spec.md`` section 5.
    """

    def __init__(
        self,
        cfg: config.TrainConfig,
        obs_dim: int,
        act_dim: int,
        risk_model: types.RiskModel,
    ):
        """Builds actor, critics, targets, temperatures, and optimizers.

        Args:
            cfg: The training configuration.
            obs_dim: Observation size.
            act_dim: Action size.
            risk_model: The batched failure predictor used by the actor
                penalty and updated alongside the agents.
        """
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.risk_model = risk_model
        num_agents = cfg.num_agents
        self._num_qs = cfg.num_qs
        self._num_min_qs = cfg.num_min_qs

        # The reference actor trunk has no LayerNorm; only the critic
        # does (reference/upstream_jax/rlpd/agents/sac/sac_learner.py).
        self.actor_trunk = networks.BatchedMLP(
            num_agents, obs_dim, cfg.hidden_dims
        ).to(self.device)
        trunk_out = cfg.hidden_dims[-1]
        self.actor_mean = networks.BatchedLinear(
            num_agents, trunk_out, act_dim
        ).to(self.device)
        self.actor_log_std = networks.BatchedLinear(
            num_agents, trunk_out, act_dim
        ).to(self.device)

        critic_members = num_agents * cfg.num_qs
        self.critic = networks.BatchedMLP(
            critic_members,
            obs_dim + act_dim,
            cfg.hidden_dims,
            out_dim=1,
            use_layer_norm=cfg.critic_layer_norm,
        ).to(self.device)
        self.target_critic = networks.BatchedMLP(
            critic_members,
            obs_dim + act_dim,
            cfg.hidden_dims,
            out_dim=1,
            use_layer_norm=cfg.critic_layer_norm,
        ).to(self.device)
        self.target_critic.load_state_dict(self.critic.state_dict())
        self.target_critic.requires_grad_(False)

        self.log_temp = torch.nn.Parameter(
            torch.full(
                (num_agents,),
                math.log(cfg.init_temperature),
                device=self.device,
            )
        )
        if cfg.target_entropy is None:
            self.target_entropy = -act_dim / 2.0
        else:
            self.target_entropy = cfg.target_entropy

        # Agent s runs arm s // len(seeds) with seed s % len(seeds).
        lams, shaping = [], []
        for lam, coef in cfg.arms:
            lams.extend([lam] * len(cfg.seeds))
            shaping.extend([coef] * len(cfg.seeds))
        self.lam = torch.tensor(lams, device=self.device)
        self.shaping_coefs = torch.tensor(shaping, device=self.device)

        actor_params = (
            list(self.actor_trunk.parameters())
            + list(self.actor_mean.parameters())
            + list(self.actor_log_std.parameters())
        )
        self.actor_opt = torch.optim.Adam(actor_params, lr=cfg.actor_lr)
        self.critic_opt = torch.optim.Adam(
            self.critic.parameters(), lr=cfg.critic_lr
        )
        self.temp_opt = torch.optim.Adam([self.log_temp], lr=cfg.temp_lr)

        if cfg.compile_update:
            # The critic step runs utd_ratio times per environment step
            # and dominates wall time; tracing it fuses the many small
            # kernels the batched ensembles emit without reordering the
            # update itself.
            self._update_critic = torch.compile(  # type: ignore[method-assign]
                self._update_critic
            )

    def _dist(self, obs: torch.Tensor) -> distributions.TanhNormal:
        """Runs the actor on observations of shape [S, N, obs_dim]."""
        feats = self.actor_trunk(obs)
        return distributions.TanhNormal(
            self.actor_mean(feats), self.actor_log_std(feats)
        )

    def _q(
        self,
        critic: networks.BatchedMLP,
        obs: torch.Tensor,
        act: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluates a critic ensemble.

        Args:
            critic: The online or target critic network.
            obs: Float tensor of shape [S, N, obs_dim].
            act: Float tensor of shape [S, N, act_dim].

        Returns:
            Float tensor of shape [S, E, N].
        """
        num_agents, num_rows, _ = obs.shape
        x = torch.cat([obs, act], dim=-1)
        x = (
            x.unsqueeze(1)
            .expand(-1, self._num_qs, -1, -1)
            .reshape(num_agents * self._num_qs, num_rows, -1)
        )
        q = critic(x)
        return q.reshape(num_agents, self._num_qs, num_rows)

    def _temperature(self) -> torch.Tensor:
        """Returns the detached per-agent temperature of shape [S, 1]."""
        return self.log_temp.exp().detach()[:, None]

    def _update_critic(self, batch: types.Batch) -> torch.Tensor:
        """Runs one critic step on a mini-batch.

        Mirrors ``update_critic`` in the reference: next actions are
        sampled from the current actor, the target is the minimum over a
        fresh random subset of ``num_min_qs`` target members, and the
        Polyak update runs after every step.

        Args:
            batch: Tensors of shape [S, batch_size, ...].

        Returns:
            Per-agent critic losses of shape [S], detached.
        """
        obs = batch["observations"]
        num_agents, num_rows, _ = obs.shape
        with torch.no_grad():
            dist = self._dist(batch["next_observations"])
            next_actions, next_log_probs = dist.rsample_with_log_prob()
            all_next_q = self._q(
                self.target_critic, batch["next_observations"], next_actions
            )
            subset = torch.stack(
                [
                    torch.randperm(self._num_qs, device=self.device)[
                        : self._num_min_qs
                    ]
                    for _ in range(num_agents)
                ]
            )
            picked = torch.gather(
                all_next_q,
                1,
                subset[:, :, None].expand(-1, -1, num_rows),
            )
            next_q = picked.min(dim=1).values
            target = (
                batch["rewards"] + self.cfg.discount * batch["masks"] * next_q
            )
            if self.cfg.backup_entropy:
                target = target - (
                    self.cfg.discount
                    * batch["masks"]
                    * self._temperature()
                    * next_log_probs
                )
        q = self._q(self.critic, obs, batch["actions"])
        per_agent = ((q - target[:, None, :]) ** 2).mean(dim=(1, 2))
        self.critic_opt.zero_grad(set_to_none=True)
        per_agent.sum().backward()
        self.critic_opt.step()
        with torch.no_grad():
            for p, tp in zip(
                self.critic.parameters(),
                self.target_critic.parameters(),
                strict=True,
            ):
                tp.lerp_(p, self.cfg.tau)
        return per_agent.detach()

    def act(self, obs: np.ndarray, evaluate: bool = False) -> np.ndarray:
        """Chooses actions for all agents.

        Args:
            obs: Float array of shape [S, obs_dim].
            evaluate: True uses the deterministic mode; False samples.

        Returns:
            Float array of shape [S, act_dim] in [-1, 1].
        """
        with torch.no_grad():
            obs_t = torch.as_tensor(
                obs, dtype=torch.float32, device=self.device
            )[:, None, :]
            dist = self._dist(obs_t)
            if evaluate:
                actions = dist.mode()
            else:
                actions, _ = dist.rsample_with_log_prob()
        return actions[:, 0, :].cpu().numpy()

    def update(self, batch: types.Batch) -> dict[str, np.ndarray]:
        """Runs one full RLPD update on a UTD-sized batch.

        Slices the batch into ``utd_ratio`` consecutive mini-batches,
        updates the critics on each, then updates actor, temperature,
        and the risk model on the last mini-batch, as the reference
        ``update`` does.

        Args:
            batch: Tensors of shape [S, utd_ratio * batch_size, ...].

        Returns:
            Per-agent diagnostics, each an array of shape [S], plus the
            risk model's own metrics.
        """
        utd = self.cfg.utd_ratio
        total_rows = batch["rewards"].shape[1]
        if total_rows % utd != 0:
            raise ValueError("Batch rows must be divisible by utd_ratio.")
        rows = total_rows // utd
        mini: types.Batch = batch
        for i in range(utd):
            mini = {
                key: value[:, i * rows : (i + 1) * rows]
                for key, value in batch.items()
            }  # type: ignore[assignment]
            critic_loss = self._update_critic(mini)

        obs = mini["observations"]
        dist = self._dist(obs)
        actions, log_probs = dist.rsample_with_log_prob()
        q_mean = self._q(self.critic, obs, actions).mean(dim=1)
        alpha = self._temperature()
        per_agent = (alpha * log_probs - q_mean).mean(dim=1)
        penalty = torch.zeros_like(per_agent)
        if bool((self.lam != 0).any()):
            kappa = q_mean.abs().mean(dim=1, keepdim=True).detach()
            prob = self.risk_model.prob(obs, actions)
            penalty = (self.lam[:, None] * kappa * prob).mean(dim=1)
            per_agent = per_agent + penalty
        self.actor_opt.zero_grad(set_to_none=True)
        per_agent.sum().backward()
        self.actor_opt.step()

        entropy = -log_probs.mean(dim=1).detach()
        temp_per_agent = self.log_temp.exp() * (entropy - self.target_entropy)
        self.temp_opt.zero_grad(set_to_none=True)
        temp_per_agent.sum().backward()
        self.temp_opt.step()

        risk_metrics = self.risk_model.update(mini)

        def to_np(tensor: torch.Tensor) -> np.ndarray:
            """Moves a per-agent diagnostic to the host."""
            return tensor.detach().cpu().numpy()

        metrics: dict[str, np.ndarray] = {
            "critic_loss": to_np(critic_loss),
            "actor_loss": to_np(per_agent),
            "q_mean": to_np(q_mean.mean(dim=1)),
            "entropy": to_np(entropy),
            "temperature": to_np(self.log_temp.exp()),
            "risk_penalty": to_np(penalty),
        }
        for key, value in risk_metrics.items():
            metrics[key] = np.asarray(value)
        return metrics
