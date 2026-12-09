# rlpd_fa: failure-aware RLPD

A PyTorch port of [ikostrikov/rlpd](https://github.com/ikostrikov/rlpd)
(MIT) extended with a failure predictor that penalizes actions whose
predicted probability of entering a failed state within a short horizon is
high. The original algorithm is described in:

> Ball, P. J., Smith, L., Kostrikov, I., & Levine, S. (2023). Efficient
> Online Reinforcement Learning with Offline Data. *ICML 2023*.
> https://arxiv.org/abs/2302.02948

The unmodified reference implementation lives in `reference/upstream_jax/`
and is not installed; `docs/upstream_spec.md` records the exact behavior
the port matches, and `docs/implementation_spec.md` is the project
contract.

## Quickstart

```bash
git clone <repository-url>
cd <repository>
source scripts/env.sh
uv sync
uv run pytest -q
```

## Data

## Running

## Results
