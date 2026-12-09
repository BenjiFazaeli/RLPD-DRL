# Failure aware RLPD

This repository contains a PyTorch port of Reinforcement Learning with
Prior Data (RLPD), extended with a learned failure predictor that
penalizes actions whose predicted probability of entering a failed state
within a configurable horizon is high. The Python package is named
`rlpd_fa`, where fa abbreviates failure aware. The original algorithm is
described in the following paper.

> Ball, P. J., Smith, L., Kostrikov, I., & Levine, S. (2023). Efficient
> Online Reinforcement Learning with Offline Data. *ICML 2023*.
> https://arxiv.org/abs/2302.02948

The unmodified reference implementation from
[ikostrikov/rlpd](https://github.com/ikostrikov/rlpd) is kept in
`reference/upstream_jax/` and is not installed. The document
`docs/upstream_spec.md` records the exact behavior the port matches. The
document `docs/implementation_spec.md` is the project contract. Work is
coordinated through GitHub issues written as described in
`docs/issue_style_guide.md`.

## Method

RLPD trains Soft Actor Critic (SAC) online while mixing offline and
online replay data. Each update batch of 256 rows contains equal numbers
of offline and online transitions. The critic is an
[ensemble of ten networks with layer normalization](https://github.com/BenjiFazaeli/RLPD-DRL/blob/1f763d3e3eb3eafc2a9bbb1b3bfeb6913ba11c65/rlpd_fa/config.py#L96-L98),
trained with
[twenty gradient updates per environment step](https://github.com/BenjiFazaeli/RLPD-DRL/blob/1f763d3e3eb3eafc2a9bbb1b3bfeb6913ba11c65/rlpd_fa/config.py#L80),
and the bootstrap target takes the
[minimum over a random subset of the target ensemble](https://github.com/BenjiFazaeli/RLPD-DRL/blob/1f763d3e3eb3eafc2a9bbb1b3bfeb6913ba11c65/reference/upstream_jax/rlpd/agents/sac/sac_learner.py#L205-L219).

Our extension adds an auxiliary failure predictor

```math
p_\psi(s_t, a_t) = P\left(\text{failure within the next } H \text{ steps} \mid s_t, a_t\right).
```

The predictor is trained with binary cross entropy on transitions whose
labels are known.

```math
\mathcal{L}_{\mathrm{fail}}(\psi) = -\mathbb{E}_{(s_t, a_t, y_t)}
\left[ y_t \log p_\psi(s_t, a_t) + (1 - y_t) \log\left(1 - p_\psi(s_t, a_t)\right) \right]
```

A transition is labeled $y_t = 1$ when a failed state is reached within
$H$ steps in the same episode. It is labeled $y_t = 0$ when the whole
window was observed without failure, or when the episode truly
terminated first. It is excluded from the loss when its state is already
failed, or when the episode was truncated before the window closed, so
an unknown future is never treated as safe. Failure is a state predicate
defined by the task, for example the hand drops the object. Failure
never terminates an episode, and the predictor input contains no future
information.

The predicted risk enters the actor objective as a penalty.

```math
\mathcal{L}_{\mathrm{actor}}(\theta) = \mathbb{E}_{s \sim \mathcal{D},\, a \sim \pi_\theta}
\left[ \alpha \log \pi_\theta(a \mid s) - \bar{Q}(s, a) + \lambda\, \kappa\, p_\psi(s, a) \right],
\qquad \kappa = \operatorname{sg}\!\left(\mathbb{E}\left[\lvert \bar{Q}(s, a) \rvert\right]\right)
```

Here $\bar{Q}$ is the mean of the critic ensemble, $\alpha$ is the SAC
temperature, and $\operatorname{sg}$ stops gradients. The factor
$\kappa$ keeps $\lambda$ comparable across tasks and training stages,
and the same normalization of an auxiliary actor term by the critic
magnitude is used by Fujimoto and Gu (2021) in their minimalist offline
reinforcement learning method. The actor receives gradients from the
penalty with respect to the action only, and the parameters of the
predictor are trained solely by the supervised loss above. Setting
$\lambda = 0$ recovers the baseline RLPD objective exactly, and that
comparison is the main experiment. A further control arm replaces the
predictor with reward shaping, which subtracts a constant penalty when a
transition enters a failed state.

## Simulation benchmarks

The main benchmark will be selected after a short simulator feasibility
study. Section 5 of `docs/implementation_spec.md` records the candidates
and will record the decision. The candidates follow in order of
preference.

1. The preferred candidate is one
   [Adroit](https://robotics.farama.org/envs/adroit_hand/) manipulation
   task, which is door, relocate, or pen, simulated in parallel on a
   graphics processing unit through
   [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp), with
   an offline dataset that we generate ourselves from scripted, noisy,
   random, and failing behavior.
2. The contingency is the same Adroit task on ordinary
   [MuJoCo](https://github.com/google-deepmind/mujoco), vectorized
   across processor cores, if MuJoCo Warp integration proves too
   expensive.
3. The third choice is the AntMaze suite from
   [D4RL](https://github.com/Farama-Foundation/D4RL), which stands for
   Datasets for Deep Data Driven Reinforcement Learning, with its
   original datasets, optionally joined by the Adroit pen task with its
   demonstration data.

A separate environment with a point mass in two dimensions and an
explicit hazard region accompanies the educational notebook. It is a
teaching aid and not a benchmark.

## Getting started

The following commands install the environment and run the test suite.

```bash
git clone <repository-url>
cd <repository>
source scripts/env.sh
uv sync
uv run pytest -q
```

## Data

This section will describe offline dataset generation or download once
the benchmark is selected.

## Running experiments

This section will list the training and evaluation commands once the
training entry point is implemented.

## Results

This section will summarize the experimental results.
