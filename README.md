# Failure Aware RLPD

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BenjiFazaeli/RLPD-DRL/blob/main/notebooks/rlpd_explained.ipynb)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)](https://pytorch.org)
[![Tests](https://img.shields.io/badge/tests-82%20passing-brightgreen)](tests/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

![Thirty evaluation rollouts per arm on the point-mass teaching task](assets/trajectories.png)

*Thirty evaluation rollouts per arm from the explainer notebook. Both
agents reach the goal every time, but the baseline crosses the hazard in
all thirty episodes while the failure aware agent, trained with a
learned failure predictor penalizing its actor, detours around it in
every one.*

This repository contains a PyTorch port of Reinforcement Learning with
Prior Data (RLPD), extended with a learned failure predictor that
penalizes actions whose predicted probability of entering a failed state
within a configurable horizon is high. The Python package is named
`rlpd_fa`, where fa abbreviates failure aware. The original algorithm is
described in the following paper.

> Ball, P. J., Smith, L., Kostrikov, I., & Levine, S. (2023). Efficient
> Online Reinforcement Learning with Offline Data. *ICML 2023*.
> https://arxiv.org/abs/2302.02948

## Explainer Notebook

The quickest way to see the method work is the notebook
[`notebooks/rlpd_explained.ipynb`](notebooks/rlpd_explained.ipynb). It
trains RLPD as published next to the failure aware variant on a small
point mass task with a hazard, in a few minutes on a laptop processor,
and compares the trajectories, the predicted risk, and the learning
curves of the two methods. Every algorithmic component comes from the
`rlpd_fa` package: the notebook renders each equation beside the package
source that executes it, so the code shown is the code the benchmark
experiments run. The Colab badge at the top of this page opens it in
the browser, where its first code cell installs the package; no
simulator or dataset download is needed.
To run it locally instead:

```bash
source scripts/env.sh
uv sync --group notebook
uv run jupyter lab notebooks/rlpd_explained.ipynb
```

## Upstream Reference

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
\qquad \kappa = \mathrm{sg}\left(\mathbb{E}\left[\lvert \bar{Q}(s, a) \rvert\right]\right)
```

Here $\bar{Q}$ is the mean of the critic ensemble, $\alpha$ is the SAC
temperature, and $\mathrm{sg}$ stops gradients. The factor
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

## Simulation Benchmarks

The main benchmark is the AntMaze suite from
[D4RL](https://github.com/Farama-Foundation/D4RL), which stands for
Datasets for Deep Data Driven Reinforcement Learning, with its original
datasets, optionally joined by the Adroit pen task with its
demonstration data. We chose it to stay directly comparable to the
published RLPD results, and a baseline canary run on the smallest maze
is compared against the published learning curve before any extension
result is trusted. A simulator feasibility study of a GPU accelerated
alternative preceded the decision and is recorded in
`docs/feasibility.md`. Simulation runs on processor cores, and the
graphics processing unit hosts the batched learner.

A separate environment with a point mass in two dimensions and an
explicit hazard region accompanies the educational notebook. It is a
teaching aid and not a benchmark.

## Getting Started

The following commands install the environment and run the test suite.

```bash
git clone https://github.com/BenjiFazaeli/RLPD-DRL
cd RLPD-DRL
source scripts/env.sh
uv sync
uv run pytest -q
```

## Data

The AntMaze datasets download automatically through d4rl on first use
into `$D4RL_DATASET_DIR`. The whole legacy MuJoCo stack comes from the
`d4rl` extra.

<details>
<summary><b>MuJoCo stack setup and the optional Adroit pen task</b></summary>

```bash
source scripts/env.sh
source scripts/setup_env.sh
uv sync --extra d4rl
source scripts/setup_env.sh
```

The second `source scripts/setup_env.sh` lets the script install the
`mj_envs` fork for the optional Adroit pen task into the freshly
created environment; re-sourcing is otherwise harmless. The pen task
additionally needs the AWAC demonstration files `pen2_sparse.npy` and
`pen_bc_sparse4.npy` in `$RLPD_DATA_DIR/awac-data`. The reference RLPD
README distributes them through a Google Drive link that currently
returns a not found error, so the offline loader raises an error naming
the expected path until the files are placed there by hand.

</details>

## Running Experiments

A training job runs every agent of one comparison, arms times seeds, in
a single batched process on one device. The command below trains the
baseline and the failure aware arm on the smallest maze with the
defaults from the implementation spec (300k environment steps, UTD 20,
evaluation every 10k steps).

```bash
source scripts/env.sh
source scripts/setup_env.sh
uv run python -m rlpd_fa.train --task antmaze-umaze-v2 --job-id umaze-demo
```

`--arms`, `--seeds`, `--lam`, `--max-steps`, and `--device` select the
comparison; `--help` lists all options. Logs are written under
`$RLPD_RESULTS_DIR/<job-id>/` as `train.csv` and `eval.csv`, flushed
after every write. The full run matrix from
`docs/implementation_spec.md` section 9 is generated and submitted to
Slurm with

```bash
uv run python scripts/make_jobs.py --jobs J1 J2 J3 --submit
```

and figures are produced from one or more results directories with

```bash
uv run python scripts/plot_results.py \
    --results-dirs "$RLPD_RESULTS_DIR" --out "$RLPD_RESULTS_DIR/figures"
```

## Results

The port is validated statistically against the published learning
curves. A canary run of the unmodified baseline on antmaze-umaze-v2 with
ten seeds and 300k environment steps reached a final mean normalized
score of 99.2 with a per-seed minimum of 97, against a published band of
roughly 93 to 95, so the reproduction gate is passed.

For the extension, on umaze the failure aware arm matches the baseline
score (99.1 against 98.9 over ten seeds) while flipping 41 percent less
often in evaluation (0.48 against 0.82 percent of episodes). On umaze
diverse the failure rate halves while nine of ten seeds match the
baseline score. On the medium and large mazes the picture is mixed, and
the remaining jobs of the run matrix are still completing; the
accompanying project report carries the full tables and analysis.

## License

This project carries the MIT license of the RLPD reference
implementation, reproduced below and in `LICENSE`. The vendored copy in
`reference/upstream_jax/` keeps its own identical license file.

<details>
<summary><b>Full license text</b></summary>

```text
MIT License

Copyright (c) 2022 Ilya Kostrikov, Philip J. Ball, Laura Smith

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

</details>
