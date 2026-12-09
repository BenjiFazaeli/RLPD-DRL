# Implementation spec: failure-aware RLPD in PyTorch

This is the shared contract for the project. Every work package (WP) builds
against it. Changes are proposed in writing and applied by agreement.
Work is coordinated through GitHub issues on the shared repository,
written per `docs/issue_style_guide.md`.

## 1. Layout and work packages

```
<repository root>/
  README.md  LICENSE  pyproject.toml  uv.lock  .python-version  .gitignore
  docs/implementation_spec.md        this document
  docs/upstream_spec.md              values read from the reference code
  reference/upstream_jax/            unmodified upstream RLPD (MIT), not installed
  rlpd_fa/types.py  config.py                          scaffold (frozen)
  rlpd_fa/networks.py  distributions.py  replay.py
  rlpd_fa/learner.py  train.py  evaluate.py            WP A
  rlpd_fa/envs/d4rl_env.py  envs/ogbench_env.py
  rlpd_fa/envs/failure_events.py  data/offline.py      WP B
  rlpd_fa/failure/labels.py  predictor.py  metrics.py  WP C
  rlpd_fa/envs/point_mass_2d.py  notebooks/            WP D
  scripts/env.sh                                       scaffold
  scripts/benchmark_throughput.py                      WP A
  scripts/setup_env.sh  base_rates.py  make_jobs.py    WP B
  scripts/plot_results.py                              WP C
  slurm/job.sbatch                                     WP B
  tests/                                               each WP, own modules
```

## 2. Paths and storage

- Code, scripts, and docs contain no absolute paths, usernames, or
  home-directory locations.
- Run `source scripts/env.sh` before anything else (it works from any
  directory). It sets `RLPD_ROOT` from its own location and exports:
  - `RLPD_SCRATCH`: per-user root for everything large. Default
    `$(readlink -f "$HOME/scratch")/rlpd-cache`; export your own value first
    to override. Must contain no spaces; the script refuses otherwise.
  - `UV_CACHE_DIR=$RLPD_SCRATCH/uv-cache`,
    `UV_PYTHON_INSTALL_DIR=$RLPD_SCRATCH/uv-python`,
    `UV_PROJECT_ENVIRONMENT=$RLPD_SCRATCH/venv` (outside the repository),
    `XDG_CACHE_HOME=$RLPD_SCRATCH/xdg-cache`.
  - `MPLCONFIGDIR`, `TORCH_HOME`, `TORCHINDUCTOR_CACHE_DIR`,
    `TRITON_CACHE_DIR`, `CUDA_CACHE_PATH`, `HF_HOME`, `IPYTHONDIR`,
    `JUPYTER_CONFIG_DIR`, `JUPYTER_DATA_DIR`, `JUPYTER_RUNTIME_DIR`,
    `WANDB_DIR`, each under `$RLPD_SCRATCH`, and `WANDB_MODE=disabled`.
  - `MUJOCO_PY_MUJOCO_PATH=$RLPD_SCRATCH/mujoco/mujoco210`, with its `bin/`
    prepended to `LD_LIBRARY_PATH`.
  - `RLPD_DATA_DIR=$RLPD_SCRATCH/data`,
    `D4RL_DATASET_DIR=$RLPD_DATA_DIR/d4rl`,
    `RLPD_RESULTS_DIR` (default `$RLPD_SCRATCH/results`).
  - Optional, used only if set: `RLPD_SLURM_ACCOUNT`, `RLPD_GPU_PARTITION`,
    `RLPD_CPU_PARTITION`.
  The script creates these directories, is idempotent, and works when the
  repository path contains spaces.
- The repository path may contain spaces. Quote every path in shell, pass
  paths to subprocesses as argument lists, and give Slurm paths as
  command-line arguments rather than in `#SBATCH` lines.
- Nothing is written under the home directory, and nothing large is
  written inside the repository.

## 3. Python environment (uv)

- Python 3.10 for all project work, managed by uv and pinned in
  `.python-version`. The package declares `requires-python = ">=3.10"` so
  that its core also installs on newer interpreters such as the one in
  Google Colab. `uv sync` installs the package, the base dependencies, and
  the dev group. The extras are `--extra d4rl` for the legacy MuJoCo stack
  and `--extra ogbench` for the fallback benchmark, and the dependency group
  `notebook` holds the notebook tools. Run all Python through `uv run`.
  Commit `uv.lock`.
- Base dependencies are `torch` 2.x, `numpy`, `scikit-learn`, `pandas`,
  `matplotlib`, and `tqdm`. The PyPI Linux wheels of `torch` include CUDA,
  so confirm `torch.cuda.is_available()` on a GPU node. The dev group holds
  `pytest` and `ruff`, and the notebook group holds `jupyterlab`,
  `ipywidgets`, and `nbconvert`.
- The `d4rl` extra holds `numpy<2`, `gym==0.23.1`, `h5py`, `cython<3`,
  `mujoco-py>=2.1,<2.2`, `patchelf`, and D4RL from
  `git+https://github.com/Farama-Foundation/D4RL`. This stack runs on
  Python 3.10 only, so every entry carries the marker
  `python_version < '3.11'`. D4RL's own dependency list is replaced through
  `[[tool.uv.dependency-metadata]]` so that only what AntMaze needs is
  installed, without pybullet. Drop to `numpy<1.24` only if old code hits
  removed numpy aliases.
- mujoco-py compiles itself on first import. It needs:
  - the MuJoCo 2.1.0 binaries (`mujoco210-linux-x86_64.tar.gz` from the
    deepmind/mujoco GitHub releases) in `$MUJOCO_PY_MUJOCO_PATH`;
  - OpenGL, OSMesa, and GLEW headers and libraries. Try, in order: system
    packages; environment modules; a micromamba prefix under
    `$RLPD_SCRATCH` holding only conda-forge `mesalib` and `glew` (no
    Python packages); an Apptainer image as a last resort.
  `scripts/setup_env.sh` encodes the route that works and exports `CPATH`,
  `LIBRARY_PATH`, and `LD_LIBRARY_PATH` as needed.
- Import `mujoco_py` once on a compute node before launching parallel jobs.
- Downloads run on a login node. Training, GPU checks, and anything over a
  few minutes run through Slurm.

## 4. Code conventions

- Google Python Style Guide:
  - module docstring in every file;
  - docstrings on every public module, class, function, and method: a
    one-line summary ending in a period, then `Args:`, `Returns:`,
    `Raises:`, `Yields:`, `Attributes:` as applicable;
  - type annotations on public signatures; 80-column lines; 4-space indent;
  - import packages and modules, not individual names (typing excepted);
  - naming: `module_name`, `ClassName`, `function_name`, `CONSTANT_NAME`,
    `_private`.
- Document tensor shapes in docstrings, e.g. "obs: Float tensor of shape
  [S, N, obs_dim]." (S = agents, E = ensemble members, N = rows).
- Comments explain why, in complete sentences. No commented-out code, no
  TODOs.
- Ported logic names its source in the docstring, e.g. "Mirrors `combine`
  in `reference/upstream_jax/train_finetuning.py`."
- Shell scripts: header comment, `set -euo pipefail`, every path quoted.
- `uv run ruff format`, `uv run ruff check`, and `uv run pytest -q` must
  pass. Ruff settings: line length 80, target py310, rules E F W I N D B
  UP, pydocstyle convention google, `reference/` excluded.
- Each WP edits only its own files. Changes to `rlpd_fa/types.py` or this
  document are proposed first.
- Algorithm semantics never change silently to make code run. Results,
  timings, and run claims are reported only for runs that actually happened.

## 5. Decisions

- PyTorch 2.x, CUDA when available, TF32 matmuls on.
- Agent batching: one process trains S independent agents (seeds x arms)
  in lockstep.
  - Every parameter has a leading agent dimension; critic parameters are
    [S*E, ...].
  - Per-agent losses are summed, with plain Adam on the stacked parameters
    and no global gradient clipping, so agents stay independent.
  - Each agent has its own environment, online buffer, and random stream.
- Benchmark (decided 2026-12-08, after the study in
  `docs/feasibility.md`): original D4RL antmaze-{umaze, umaze-diverse,
  medium-play, medium-diverse, large-play, large-diverse}-v2 through
  d4rl and mujoco-py with the original datasets, to stay directly
  comparable to the published RLPD results. Optional second task:
  Adroit pen-binary-v0 with the AWAC data stored in
  `$RLPD_DATA_DIR/awac-data` (not the home path the reference uses).
  Fallback: OGBench single-task. Minari is not used.
- Simulation runs on CPU; GPU nodes host the agent-batched learner.
  GPU jobs request the cluster's cuda13 node feature, which excludes
  the cards the CUDA 13 torch wheels do not support (see
  `docs/feasibility.md`). The card type is otherwise free: arms being
  compared always share one device because they train in one batched
  process.
- Port validation: a baseline-only (lam = 0) canary on antmaze-umaze-v2
  is compared against the published RLPD learning curve before any
  failure-aware result is trusted.
- Arms are per-agent coefficients (lam, shaping_coef):
  - baseline (0, 0);
  - failure-aware (lam > 0, 0);
  - shaping control (0, c > 0).
  Initial values: lam = 0.3 (sweep 0.1 and 1.0); c = 5.0.
- Failure events are state predicates; episodes never terminate on them.
  - AntMaze flip: uprightness = 1 - 2*(qx^2 + qy^2) < 0, from the torso
    quaternion (w, x, y, z) at qpos[3:7] (verify that this equals obs[3:7]).
  - Pen drop: pen height below the threshold in the environment's own
    reward code.
- Horizon H: AntMaze 20, Pen 10.
- Budget and protocol, matching the RLPD paper: 300k environment
  steps per run, 10 seeds per arm, and 100 evaluation episodes at every
  evaluation point (every 10k steps; the paper does not state its
  interval). Report D4RL scores as
  100 * env.get_normalized_score(return), which on AntMaze is the
  percentage of successful trials, and aggregate as mean and standard
  deviation across seeds as the paper does.

## 6. Upstream behavior to match

Confirmed (reference `train_finetuning.py`, its README, the RLPD paper):
- Each update batch of 256 is 128 offline + 128 online rows. For UTD u,
  sample u*256 rows, put offline rows at even and online rows at odd
  indices (`combine`), then slice into u consecutive mini-batches. UTD = 20.
- Bootstrap mask = 0 only on true termination; time-limit truncation
  bootstraps (the reference checks `TimeLimit.truncated`).
- Ensemble of 10 critics with LayerNorm.
- Random actions for the first 5000 environment steps.
- Actions rescaled to [-1, 1]. Evaluation environment seeded with seed + 42.
- AntMaze: hidden (256, 256, 256), num_min_qs = 1, backup_entropy False,
  and rewards shifted by -1 in the sampled batch (offline and online).
- pen-binary: hidden (256, 256, 256), backup_entropy False, BC data
  included.

Resolved in `docs/upstream_spec.md`:
- whether actor and temperature update once per environment step on the
  last mini-batch, and whether the actor loss uses the ensemble-mean Q;
- the target: min over a random subset of num_min_qs target critics;
- default num_min_qs, learning rates, initial temperature, target entropy,
  tau, discount, log-std bounds, LayerNorm/activation order, dropout,
  initialization;
- offline loader details: action clipping, masks, episode boundaries;
- evaluation and score normalization per task.

## 7. Frozen interfaces (`rlpd_fa/types.py`)

- Batch: dict of tensors on device, shape [S, N, ...], with keys
  observations, actions, rewards, masks, next_observations, fail_onset (the
  transition enters a failed state), fail_labels, label_valid. Rows
  interleave offline and online as in section 6.
- OfflineData: numpy arrays over T transitions with the same keys (no S
  dimension), plus failed_cur, failed_next, episode_ends, terminals.
- EnvAdapter: reset(seed) -> obs; step(action) -> (obs, reward,
  terminated, truncated, info). info always has bools success, failed,
  fail_onset.
- Labels for a transition t whose state s_t is not failed:
  - label 1 if a failed state s_{t+k}, 1 <= k <= H, is reached in the same
    episode;
  - label 0 if not, and either the whole window was observed or the
    episode truly terminated first;
  - label_valid = 0 if s_t is already failed, or if the episode was
    truncated before the window closed with no failure.
  Online rows keep label_valid = 0 until their episode ends and labels are
  written.
- RiskModel protocol:
  - prob(obs, act) -> [S, N] probabilities, differentiable with respect to
    act, creating no gradients on its own parameters;
  - update(batch) -> dict[str, float], one supervised step on valid rows.
- Actor loss per agent (mean over rows):
  alpha * log_pi - Q_mean(s, a_pi) + lam * kappa * prob(s, a_pi), where
  kappa = stop_grad(mean |Q_mean(s, a_pi)|). lam = 0 must reproduce the
  baseline loss and gradients exactly.
- Shaping: reward' = reward - shaping_coef * fail_onset, applied at
  sampling time.

## 8. Logs

Written under `$RLPD_RESULTS_DIR/<job_id>/` and flushed after every write:
- `eval.csv`: job_id, task, agent, seed, arm, lam, shaping_coef,
  env_step, return, normalized_score, success_rate, failure_rate, wall_s.
- `train.csv`: job_id, agent, env_step, critic_loss, actor_loss,
  temperature, entropy, q_mean, risk_penalty, pred_loss, pred_auroc,
  pred_auprc, pred_brier, pred_base_rate.

The plotting script accepts several results directories, so each
person's results can be combined.

## 9. Run matrix

| Job | Task | Agents (arms x seeds) | Steps | Submitted by |
|---|---|---|---|---|
| J1 | antmaze-umaze-v2 (canary, first) | 2 x 10 | 300k | WP A |
| J2 | antmaze-umaze-diverse-v2 | 2 x 10 | 300k | WP A |
| J3 | antmaze-medium-play-v2 | 2 x 10 | 300k | WP A |
| J4 | antmaze-medium-diverse-v2 | 2 x 10 | 300k | WP B |
| J5 | antmaze-large-play-v2 | 2 x 10 | 300k | WP B |
| J6 | antmaze-large-diverse-v2 | 2 x 10 | 300k | WP B |
| J7 | dropped (see section 5 on Adroit) | - | - | - |
| J8 | lam sweep (0.1, 1.0) on the task with the most failures | 2 x 10 | 300k | WP C |
| J9 | spare | - | - | WP C |

- Submit jobs with
  `uv run python scripts/make_jobs.py --jobs <ids> --submit` after
  `source scripts/env.sh`.
- If the umaze canary is still at 0% success after ~100k steps, stop all
  jobs and investigate.
- Walltime sizing (measured 2026-12-09 on L40S, umaze, 20k-step probes):
  a 2 x 10 job runs one 10k-step slice plus evaluation in 4491 s and
  projects to ~38 h, over the 16 h cap; a 2 x 5 job runs the same slice
  in 1652 s and projects to ~14 h worst case (~12 h at steady state).
  Each J1-J6 row therefore also exists as half jobs `J1a`/`J1b` ...
  `J6a`/`J6b` (seeds 0-4 and 5-9), with both arms sharing one device
  inside every half. `make_jobs.py --compile` passes the opt-in
  torch.compile knob through to training; compiled jobs need a
  revalidation canary before their results are trusted.
