# Simulator feasibility study

This study answers issue 2. It measures the Adroit door task under
ordinary MuJoCo and under MuJoCo Warp, as required by section 5 of
`docs/implementation_spec.md`. It ran on 2026 December 8.

## Setup

The measurements ran on one NVIDIA L40S on the shared cluster, with
Python 3.10.22, torch 2.14.1 with CUDA 13.0, MuJoCo 3.17.0, MuJoCo Warp
3.17.0, warp lang 1.19.0, gymnasium 1.4.0, and gymnasium robotics 1.4.2.
The command below reproduces the measurements after
`uv sync --extra warp`.

```
uv run python scripts/feasibility_spike.py --task door \
    --cpu-envs 8 --cpu-steps 500 --worlds 256 1024 4096 --warp-steps 500
```

## Measurements

| Configuration | Environment steps per second |
| --- | --- |
| Synchronous vector of 8 environments, ordinary MuJoCo, processor only | 2216 |
| MuJoCo Warp, 256 worlds | 18225 |
| MuJoCo Warp, 1024 worlds | 50580 |
| MuJoCo Warp, 4096 worlds | 99274 |

## Findings

1. The door model loads and steps in MuJoCo Warp with no unsupported
   feature errors, tendon driven hand included.
2. Seeded resets of the gymnasium environment reproduce exactly, and the
   step info exposes a success signal. The observation has 39 dimensions
   and the action has 28.
3. Observations transfer to torch on the graphics device without a copy
   through the host, and a small forward and backward pass produces
   finite gradients.
4. At 4096 worlds the Warp throughput is roughly 45 times the
   synchronous processor vector.
5. The torch wheels built against CUDA 13 do not support the oldest
   cluster graphics cards. A job that lands on one reports that no CUDA
   device is available and silently falls back to the processor. Jobs
   must pin a newer card type when they request a graphics device.
6. The Warp measurements step raw physics with random controls. The task
   reward, the success logic, and the reset logic of the gymnasium
   environment did not run inside Warp. The environment adapter work of
   issue 3 must port or verify that logic for batched simulation, and
   that is the main remaining engineering risk of this candidate.
7. Online training in this project runs one environment per agent, so
   learner updates rather than simulation dominate the training wall
   clock. The throughput above matters most for generating the offline
   dataset and for running many agents at once.

## Recommendation

The preferred candidate stands. We recommend the Adroit door task on
MuJoCo Warp with a dataset we generate ourselves, and ordinary MuJoCo
remains the working contingency since the same gymnasium environment
backs both. The door task is recommended over relocate and pen because
it loaded cleanly, its progress is interpretable, and its failure event
can be defined from the handle and door state.

## Decision

The project owner reviewed this study on 2026 December 8 and chose the
original D4RL AntMaze benchmark instead, valuing direct comparability
with the published RLPD results over simulation throughput. The MuJoCo
Warp path is shelved. The measurement script and the warp extra remain
in the repository as the record of this study, and the card pinning
finding above still applies to the training jobs, which keep the learner
on a graphics device while simulation runs on processor cores.
