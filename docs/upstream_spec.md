# Upstream spec: values read from the reference code

Every value below was read from `reference/upstream_jax/` (unmodified RLPD,
MIT). File paths are relative to that directory. These values resolve the
open items in `docs/implementation_spec.md` section 6 and are the targets
the PyTorch port must match.

## 1. Update schedule (`rlpd/agents/sac/sac_learner.py`, `update`)

- One `update(batch, utd_ratio)` call per environment step. The batch of
  `utd_ratio * 256` rows is sliced into `utd_ratio` consecutive
  mini-batches of 256; `update_critic` runs once per mini-batch.
- The actor updates once per call, after the critic loop, on the **last**
  mini-batch only. The temperature then updates once, using the entropy
  computed during that actor update.
- The actor loss uses the **ensemble mean** over all `num_qs` critics:
  `q = qs.mean(axis=0)`; loss is `(temperature * log_probs - q).mean()`
  with actions freshly sampled (rsample) from the current policy.
- The temperature loss is `temperature * (entropy - target_entropy)`,
  where `entropy = -log_probs.mean()` from the actor update and
  `temperature = exp(log_temp)` (`rlpd/agents/sac/temperature.py`).

## 2. Critic target (`sac_learner.py`, `update_critic`; `rlpd/networks/ensemble.py`)

- The target critic stores all `num_qs` parameter sets, Polyak-updated
  with `tau` after every critic mini-batch step
  (`optax.incremental_update`).
- For each mini-batch, `subsample_ensemble` draws `num_min_qs` of the
  `num_qs` target parameter sets uniformly **without replacement** (a
  fresh draw every mini-batch), and the target is the elementwise **min**
  over the drawn members.
- `target_q = rewards + discount * masks * min_next_q`, with next actions
  sampled (not mode) from the current actor at `next_observations`.
- With `backup_entropy`, `discount * masks * temperature * next_log_probs`
  is subtracted from `target_q` (off for AntMaze and Adroit, see section 5).
- Critic loss: `((qs - target_q) ** 2).mean()` over all `num_qs` critics
  and the batch; one shared target for all members.

## 3. Defaults (configs chain and `SACLearner.create`)

Config chain: `configs/td_config.py` -> `configs/sac_config.py` ->
`configs/rlpd_config.py`. Training uses `rlpd_config` (README commands).

| Value | Default | Source |
|---|---|---|
| actor_lr, critic_lr, temp_lr | 3e-4 each | td_config.py, sac_config.py |
| Optimizer | Adam for all three (AdamW for the critic only if `critic_weight_decay` is set; it defaults to None) | sac_learner.py |
| Gradient clipping | none | sac_learner.py |
| hidden_dims | (256, 256); (256, 256, 256) for AntMaze and Adroit via README flags | td_config.py, README.md |
| discount | 0.99 | td_config.py |
| tau | 0.005 | td_config.py |
| num_qs | 10 | rlpd_config.py |
| num_min_qs | 2; AntMaze overrides to 1 via README flag; Adroit keeps 2 | rlpd_config.py, README.md |
| critic_layer_norm | True | rlpd_config.py |
| critic_dropout_rate | None (no dropout) | sac_learner.py |
| init_temperature | 1.0, parameterized as `log_temp` | sac_config.py, temperature.py |
| target_entropy | `-action_dim / 2` when unset (it is unset) | sac_learner.py |
| backup_entropy | True default; False for AntMaze and Adroit via README flags | sac_config.py, README.md |
| use_pnorm, use_critic_resnet | False | sac_learner.py |

## 4. Networks and distribution

- MLP (`rlpd/networks/mlp.py`): per hidden layer, Dense -> Dropout (only
  if a rate is set) -> LayerNorm (only if enabled) -> ReLU. Both actor
  trunk and critic trunk use `activate_final=True`, so the last hidden
  layer is also normalized and activated. LayerNorm uses flax defaults
  (elementwise affine, eps 1e-6).
- Initialization: `xavier_uniform` (Glorot uniform) for every Dense
  kernel, zero bias (flax defaults), including output heads.
- Critic (`rlpd/networks/state_action_value.py`): input is
  `concat([obs, act], -1)` through the trunk, then a Dense(1) head,
  squeezed. Ensemble via vmap with independent initializations per member
  (`rlpd/networks/ensemble.py`).
- Actor (`rlpd/distributions/tanh_normal.py`): trunk, then separate
  Dense heads for mean and log_std (state-dependent std). `log_std` is
  clipped to **[-20, 2]**, then
  `TanhTransformedDistribution(MultivariateNormalDiag(mean, exp(log_std)))`
  (`rlpd/distributions/tanh_transformed.py`). Log-probs come from the
  tanh-transformed distribution (change of variables). Evaluation actions
  use the mode: `tanh(mean)`. Exploration actions are samples.
- Temperature (`rlpd/agents/sac/temperature.py`): a single `log_temp`
  parameter initialized to `log(init_temperature)`; the reported
  temperature is `exp(log_temp)`.

## 5. Training loop (`train_finetuning.py`)

- Flags: `batch_size=256`, `utd_ratio=20` (README), `offline_ratio=0.5`,
  `start_training=5000` via README commands (the flag default is 10000;
  the README value governs), `max_steps=300000` for AntMaze (README;
  Adroit README uses 1e6 but our budget is 300k per
  `docs/implementation_spec.md`), `eval_episodes=10`,
  `eval_interval=5000` (our protocol evaluates every 10k by its own
  choice), `pretrain_steps=0`.
- Per update: sample `256 * 20 * 0.5 = 2560` online and 2560 offline rows,
  then `combine` interleaves them with **offline rows at even indices**
  and online rows at odd indices before slicing into mini-batches.
- AntMaze only: after combining, `batch["rewards"] -= 1` — applied to
  offline and online rows alike, at sampling time (the buffers keep
  unshifted rewards).
- Bootstrap mask: `mask = 1.0` if `not done or "TimeLimit.truncated" in
  info` else `0.0`; time-limit truncation bootstraps, only true
  termination sets mask 0.
- For the first `start_training` steps, actions come from
  `env.action_space.sample()`; afterwards from policy samples.
- Environments: `wrap_gym` (`rlpd/wrappers/__init__.py`) applies
  SinglePrecision -> UniversalSeed -> `RescaleAction(env, -1, 1)` ->
  FlattenObservation (only for Dict observation spaces) -> ClipAction.
  Training env also gets `RecordEpisodeStatistics`. `env.seed(seed)` for
  training, `eval_env.seed(seed + 42)` for evaluation.
- AntMaze flags (README): `backup_entropy=False`,
  `hidden_dims=(256, 256, 256)`, `num_min_qs=1`.
- Adroit pen-binary flags (README): `backup_entropy=False`,
  `hidden_dims=(256, 256, 256)`; `num_min_qs` stays at the rlpd_config
  value 2, and `binary_include_bc=True` by default.

## 6. Offline data loaders

- D4RL (`rlpd/data/d4rl_datasets.py`): `d4rl.qlearning_dataset(env)`;
  actions clipped to `[-(1 - 1e-5), 1 - 1e-5]`;
  `masks = 1.0 - terminals`; `dones[i] = True` where
  `||observations[i+1] - next_observations[i]|| > 1e-6` (episode
  boundary) or `terminals[i] == 1`, and `dones[-1] = True`; all arrays
  cast to float32 except boolean `dones`.
- Adroit binary (`rlpd/data/binary_datasets.py`): loads
  `{pen}2_sparse.npy` expert data (first 90% of trajectories) and, with
  BC data included, `{pen}_bc_sparse4.npy` (first 90%); per-trajectory
  reward arrays drop their extra last entry; actions clipped as above;
  `remove_terminals=True` zeroes terminals, so all masks are 1; episode
  boundaries detected the same way as D4RL. Data directory is
  `~/.datasets/awac-data` upstream; the port reads
  `$RLPD_DATA_DIR/awac-data` instead.
- Online buffer (`rlpd/data/replay_buffer.py`): preallocated arrays of
  capacity `max_steps`, ring insertion, uniform sampling with replacement
  via a seeded numpy RandomState; rows hold observations, actions,
  rewards, masks, dones, next_observations.

## 7. Evaluation and scores (`rlpd/evaluation.py`)

- `evaluate` runs `num_episodes` episodes with mode (deterministic)
  actions and reports mean return and mean length through
  `RecordEpisodeStatistics`.
- The reference logs raw returns and never normalizes. Normalized scores
  in our results use the D4RL convention,
  `100 * env.get_normalized_score(return)`, as fixed in
  `docs/implementation_spec.md` section 5.

## 8. Notes

- `rlpd_config.py` sets `num_min_qs = 2`, so the implementation-spec
  statement "AntMaze: num_min_qs = 1" holds only through the README
  command-line override, not the config file.
- The reference evaluates every 5000 steps with 10 episodes; our protocol
  (every 10k, plus 100 episodes at the end) is a deliberate deviation
  recorded in `docs/implementation_spec.md` section 5.
- Pixel-specific modules (DrQ learner, encoders, memory-efficient buffer,
  V-D4RL loader, pixel configs and wrappers) were reviewed and do not
  affect the state-based pipeline ported here.
