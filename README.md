<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg">
    <img src="docs/assets/logo.svg" alt="USRL: Unified Streaming Reinforcement Learning" width="430">
  </picture>
</p>

# USRL: Unified Streaming Reinforcement Learning

A JAX benchmark for **streaming deep reinforcement learning**: agents that learn
from one transition at a time, with no replay buffer, no batch updates and no
target networks.

## Stream-Q on Breakout

On one NVIDIA H100, USRL reached **3.14 million environment steps in 7.73 minutes**.
The official Stream-Q implementation took **112.57 minutes** on the same Gymnax
Breakout task with the same hyperparameters. That is a **14.56× wall-clock speedup**
at this sample count for seed 0. Mean return over the latest 100 completed
episodes was **23.28** for USRL and **22.91** for the official implementation.
[Official Stream-Q source](https://github.com/mohmdelsayed/streaming-drl/blob/9326fc3e23a401f28087ae2e41b635888740586b/stream_q_minatar.py)

![Breakout Stream-Q learning curves for seed 0, showing episode return against wall-clock minutes (left) and environment steps (right).](docs/assets/breakout-stream-q-seed0.png)

The snapshot shows the official run through 3.14 million steps and USRL through
5 million steps. Both clocks include startup and compilation. [Curve data (CSV)](docs/assets/breakout-stream-q-seed0.csv)

## Project goals

1. **Replicate existing methods faithfully.** Stream-X (Elsayed, Lupu, Vasan &
   Mahmood, arXiv 2410.14606) is implemented in both its 2024 (v1/v2, ObGD) and
   2026 (v3, StreamingOptimizer) forms. Each detail of the official code that
   affects learning is a config flag, so the paper's behaviour can be reproduced.
2. **Evaluate new methods under one protocol.** The same environments, preprocessing,
   seeds, logging, normalization and aggregate statistics (IQM, median, mean and
   optimality gap with stratified-bootstrap CIs, probability of improvement,
   coverage counts) apply to every method. A new method is one agent class plus
   one YAML preset.

The literature survey that motivates this lives in
[`docs/survey.md`](docs/survey.md); the framework behind the code is in
[`docs/unified_framework.md`](docs/unified_framework.md).

## Install

Use Python 3.12 for all backends (EnvPool 1.2.9 requires 3.12). The classic-control runner also supports Python 3.10–3.11.

```bash
uv venv --python 3.12 .venv
```

```bash
source .venv/bin/activate
```

```bash
uv pip install -e ".[gpu,all,dev]" matplotlib
```

On headless machines `MUJOCO_GL=disable` is set automatically for DM Control.

## GPU training environments

The training CLI and Slurm sweeps require a JAX GPU by default; `--device cpu` (sweep key `device: cpu`) trains on the CPU instead, which suits small-network tasks, smoke tests and debugging, where one learner is no faster on a GPU. CPU and GPU runs of the same seed are not expected to give the same trajectory, so use one device per experiment. With the GPU-native backends, each independent learner runs its environment, action selection, update and reset inside blocks of up to 250 steps. Episode records and diagnostics are transferred at log/checkpoint boundaries. Checkpoints include simulator state, RNGs and pending diagnostic sums. JAX uses a persistent compilation cache; set `JAX_COMPILATION_CACHE_DIR` to a writable location with sufficient quota, or `JAX_ENABLE_COMPILATION_CACHE=false` for cold timing.

| Suite | Example training ID | Listed tasks |
|---|---|---:|
| Classic control | `JAX/CartPole-v1` | 3 |
| Gymnax MinAtar | `Gymnax/Breakout-MinAtar` | 5 |
| Brax | `Brax/halfcheetah` | 10 |
| MuJoCo Playground | `Playground/WalkerWalk` | 25 |
| JAXtari pixels | `JAXtari/pong` | 39 |

Use the task lists in `configs/suites/gpu_*.yaml`. The GPU lists cover the intersection of the historical benchmark tasks and these backends. Training accepts mapped historical IDs and records the canonical GPU task name in the output path and configuration. Gymnax, Brax, Playground and JAXtari have their own dynamics, rewards, observations or episode boundaries. Compute random-policy anchors on the same backend. The three classic environments use JAX random resets. JAXtari uses 4 stacked grayscale 84×84 frames and full-game boundaries. Install its sprite pack once before submitting headless jobs; the upstream installer offers alternative sprites. Historical agent-only checkpoints lack environment state and require a separate new run.

For ALE reference experiments, select `EnvPool/Pong-v5` or `configs/suites/envpool_atari58.yaml`. This path runs a synchronous CPU C++ pool with per-lane seeds and a GPU learner. Keep both JAX platforms visible (`JAX_PLATFORMS=cuda,cpu` when explicitly configured). USRL batches actions through an ordered JAX host callback and explicitly resets only finished lanes after the learner receives the final observation. The ALE profile uses minimal actions, four-frame skip, four grayscale 84×84 frames, area resizing, full-game episode boundaries, raw rewards and zero sticky-action probability. Match these settings on the official side for comparisons. Checkpoints store one action byte per seed per transition and reconstruct the pool by deterministic replay when resuming; long runs can take appreciable time to resume. EnvPool is a separate task family for reporting and normalization. The historical 58-game replication sweep now uses EnvPool; `sweeps/jaxtari_2026.yaml` selects the 39 GPU remakes.

## Quick start

```bash
# one method, one task, 4 seeds (seeds are vmapped inside one process)
usrl-run --method stream_q_2026 --env CartPole-v1 --seeds 0-3 --total-steps 50000

# override any hyperparameter or env setting
usrl-run --method stream_ac_2026 --env HalfCheetah-v4 --seeds 0-9 \
    --set agent.entropy_coeff=0.02 --set agent.v_optimizer_kwargs.lr=1e-4

# a whole sweep, locally (N jobs in parallel) or as a Slurm job array
usrl-sweep sweeps/smoke.yaml --local 3
usrl-sweep sweeps/replicate_2026_minatar.yaml            # writes submit.sbatch + jobs.txt
usrl-sweep sweeps/replicate_2026_minatar.yaml --submit   # ... and calls sbatch

# random-policy anchors (needed for normalized scores), then the report
usrl-sweep sweeps/random_baselines.yaml --submit
usrl-analyze results --out report --compare stream_q_2026 stream_sarsa_2026
```

`usrl-analyze` writes per-task tables, normalized scores, `aggregate.csv`
(IQM / median / mean / optimality gap with 95% CIs), `coverage.csv`, learning
curves and an aggregate plot.

### Optional batching for coarse hyperparameter search

Batching is off by default (`configs_per_job: 1`). For an initial sweep, set
`configs_per_job` above 1 or pass `--variants` to train compatible configurations
side by side on the same seeds. Use the results to screen out clearly weaker settings.
Keep close contenders and rerun each finalist separately on the same seeds and training
budget before selecting the final configuration. Set `configs_per_job: 1` or omit
`--variants` for these reruns, and use fresh output directories so finished screening
runs are not skipped or resumed.

For example, to screen two learning rates:

```bash
usrl-run --method stream_q_2026 --env CartPole-v1 --seeds 0-3 --variants \
    '[{"run_name": "lr3e-4", "overrides": ["agent.optimizer_kwargs.lr=3e-4"]},
      {"run_name": "lr1e-3", "overrides": ["agent.optimizer_kwargs.lr=1e-3"]}]'
```

Each configuration is written to its own run directory, exactly as if it had run alone,
so `usrl-analyze` and `usrl-status` need no changes. In a sweep file, `configs_per_job: N`
merges up to N grid/search configurations per job in this way; configurations that cannot
share a program, including initializer settings such as `sparsity`, network sizes, and
switches, are placed in separate jobs automatically. Each output directory must be distinct.
For batched runs the first directory holds the shared checkpoint; resume with the same
configurations in the same order. Batch width can change numerical results and training
trajectories. On CartPole with Stream Q and 32 seeds, the best of four closely spaced
learning rates in separate runs ranked third in the batched sweep. EnvPool tasks run
separately.

### Reusing one compilation across configurations

Hyperparameters are constants of the compiled program, so every configuration of a search
compiles again even when the persistent cache is warm. `--runtime-settings` passes the named
float agent settings to the program as inputs instead:

```bash
usrl-run --method stream_q_2026 --env CartPole-v1 --seeds 0-3 \
    --set agent.optimizer_kwargs.lr=1e-3 --runtime-settings agent.optimizer_kwargs.lr,agent.lamda
```

Runs that differ only in the values of those settings then compile to the same program and
reuse one cache entry. Unlike batching, each run keeps its own job and batch shape. In a
sweep file, `runtime_hyperparameters: true` does this for the grid and search settings that
can be inputs (the same ones that can be batched, and not a setting whose value is 0); the
rest stay constants. It is off by default because it changes the compiled program: results
can differ from the constant form by float rounding, so choose one form per experiment. Resuming requires the same set of runtime settings.

### Tracking progress

```bash
usrl-status sweeps/*.yaml > status.json   # finished / running / stale jobs per sweep and per method x suite
```

`tools/control_room.html` is the project control room (task board, milestones,
experiments, replication matrix, decision log). It is published as a private
Claude artifact; paste the `usrl-status` JSON into its *Import status*
panel to refresh sweep progress and the replication matrix.

On CartPole, `stream_ac_2024`, `stream_ac_2026`, `ac_lambda_classic` and `intentional_ac` enable the actor gradient boundary (`pi`) by default. `stream_q_2026` and `stream_sarsa_2026` enable the action-value boundary (`q`). Pass `--set agent.gradient_barrier=null` to disable it. [H100 measurements and numerical checks](comparisons/ac_compile/README.md).

### Official implementation comparisons

The following upstream revisions contain the author implementations corresponding to 11 USRL presets.
Match the task and entry point as well as the method. USRL also supports tasks beyond the upstream scripts.

| USRL preset | Upstream revision | Upstream implementation |
|---|---|---|
| `stream_q_2024`, `stream_sarsa_2024`, `stream_ac_2024` | [Stream-X 2024](https://github.com/mohmdelsayed/streaming-drl/tree/407dca7a8b584c1c20bc649053557f66e270b1e6) | `stream_q*.py`, `stream_sarsa*.py`, `stream_ac*.py` |
| `stream_q_2026`, `stream_sarsa_2026`, `stream_ac_2026`, `stream_rac_2026` | [Stream-X 2026](https://github.com/mohmdelsayed/streaming-drl/tree/9326fc3e23a401f28087ae2e41b635888740586b) | Same script families plus `stream_rac_continuous.py` |
| `intentional_q`, `intentional_ac` | [Intentional RL](https://github.com/sharifnassab/Intentional_RL/tree/e86e26fd8613ac212e9a52c3fed8a01d0a31f685) | `intentional_q_minatar.py`, `intentional_q_atari.py`, `intentional_ac.py` |
| `qrc_lambda` | [Gradient TD](https://github.com/esraaelelimy/gtd_algos/tree/76293dea9b2129d55e08bfb4178618a0a26c2dd8) | `gtd_algos/src/algorithms/qrc.py` and `experiments/gym_exps/qrc_main.py` under the same source root |
| `avg` | [AVG](https://github.com/gauthamvasan/avg/tree/0746f9327519865568ebe10355222dea1cf9ecbc) | `avg.py` and `incremental_rl/avg_ablation.py` |

The [FSD paper](https://arxiv.org/html/2611.29178v1) links an [author repository](https://github.com/esraaelelimy/ada_traces/tree/11201b68b73be3ed39809ca4f806118c6c489c38).
At the checked revision its tree contains only a README, license and gitignore, so the four FSD presets still lack an upstream training script.
For the batch `sac` baseline, the [SAC authors' code](https://github.com/haarnoja/sac) is available and the USRL preset follows [CleanRL's SAC configuration](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/sac_continuous_action.py).

An official launcher selects its own pinned dependencies, working directory and CUDA device.
Verify tensor placement in that launcher. For example, the upstream Stream-X MinAtar Q scripts
create CPU tensors by default, so a GPU comparison needs a recorded device-placement adaptation.
For 2026 Atari, also match the upstream float64 setting with `--set x64=true` in USRL.

## What is in the box

### Method and suite support

Rows use the exact preset names accepted by `usrl-run --method`. ✔ means the preset includes settings for the suite. × means it has no settings for that suite. The matrix describes configuration coverage. See the [H100 short-training protocol](#additional-gpu-task-suites) for the four newest columns. JAXtari and the EnvPool ALE reference share the Atari column.

| Method preset | Classic | MinAtar | Atari | MuJoCo | DMC | bsuite | Craftax | Navix | Kinetix |
|---|---|---|---|---|---|---|---|---|---|
| `ac_lambda_classic` | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ |
| `ac_lambda_bmg` | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ |
| `ac_lambda_fsd` | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ |
| `ac_lambda_fsd_guard` | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ |
| `ac_lambda_tobit` | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ |
| `aq_lambda` | ✔ | ✔ | ✔ | × | × | ✔ | ✔ | ✔ | × |
| `arc_lambda_fsd` | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ |
| `avg` | × | × | × | ✔ | ✔ | × | × | × | ✔ |
| `diff_stream_ac` | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ |
| `diff_stream_q` | ✔ | ✔ | ✔ | × | × | ✔ | ✔ | ✔ | × |
| `dqn1` | ✔ | ✔ | ✔ | × | × | ✔ | ✔ | ✔ | × |
| `iac` | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ |
| `intentional_ac` | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ |
| `intentional_q` | ✔ | ✔ | ✔ | × | × | ✔ | ✔ | ✔ | × |
| `popart_stream_ac` | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ |
| `popart_stream_q` | ✔ | ✔ | ✔ | × | × | ✔ | ✔ | ✔ | × |
| `ppo1` | ✔ | × | × | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ |
| `q_lambda_classic` | ✔ | ✔ | ✔ | × | × | ✔ | ✔ | ✔ | × |
| `q_lambda_bmg` | ✔ | ✔ | ✔ | × | × | ✔ | ✔ | ✔ | × |
| `q_lambda_fsd` | ✔ | ✔ | ✔ | × | × | ✔ | ✔ | ✔ | × |
| `q_lambda_fsd_guard` | ✔ | ✔ | ✔ | × | × | ✔ | ✔ | ✔ | × |
| `q_lambda_tobit` | ✔ | ✔ | ✔ | × | × | ✔ | ✔ | ✔ | × |
| `q_learning` | ✔ | ✔ | ✔ | × | × | ✔ | ✔ | ✔ | × |
| `qrc_lambda` | ✔ | ✔ | ✔ | × | × | ✔ | ✔ | ✔ | × |
| `qrc_lambda_fsd` | ✔ | ✔ | ✔ | × | × | ✔ | ✔ | ✔ | × |
| `random` | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ |
| `s2ac` | × | × | × | ✔ | ✔ | × | × | × | ✔ |
| `sac` | × | × | × | ✔ | ✔ | × | × | × | ✔ |
| `sac1` | × | × | × | ✔ | ✔ | × | × | × | ✔ |
| `sdac` | × | × | × | ✔ | ✔ | × | × | × | ✔ |
| `stream_ac_2024` | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ |
| `stream_ac_2026` | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ |
| `stream_c51_adam` | ✔ | ✔ | ✔ | × | × | ✔ | ✔ | ✔ | × |
| `stream_dqn_adam` | ✔ | ✔ | ✔ | × | × | ✔ | ✔ | ✔ | × |
| `stream_q_2024` | ✔ | ✔ | ✔ | × | × | ✔ | ✔ | ✔ | × |
| `stream_q_2026` | ✔ | ✔ | ✔ | × | × | ✔ | ✔ | ✔ | × |
| `stream_rac_2026` | × | × | × | ✔ | ✔ | × | × | × | ✔ |
| `stream_sarsa_2024` | ✔ | ✔ | ✔ | × | × | ✔ | ✔ | ✔ | × |
| `stream_sarsa_2026` | ✔ | ✔ | ✔ | × | × | ✔ | ✔ | ✔ | × |

### Methods (`configs/methods/`)

| Preset | Algorithm | Source of every default |
|---|---|--- |
| `stream_q_2026`, `stream_sarsa_2026` | Stream Q(λ) / SARSA(λ), StreamingOptimizer, ERK sparse init 95% | official code, `2026` branch; arXiv v3 |
| `stream_ac_2026` | Stream AC(λ), discrete and Gaussian | same |
| `stream_rac_2026` | Stream-RAC (streaming SAC-like, no target net) | same |
| `stream_q_2024`, `stream_sarsa_2024`, `stream_ac_2024` | ObGD (κ=2/3), per-layer sparse init 90%, time feature | official code, `2024` branch; arXiv v1/v2 |
| `q_lambda_classic`, `ac_lambda_classic` | Q(λ)/AC(λ) without any Stream-X ingredient (2024 paper's classic baselines) | arXiv 2410.14606 v1 |
| `iac` | **IAC**: AC(λ) by plain SGD, no Stream-X ingredient; default λ=0, step sizes 1e-4 | arXiv v3 App. E.1/E.4 |
| `q_learning` | one-step Q-learning by plain SGD, no Stream-X ingredient; default step size 3e-4 | arXiv v3 App. E.1/E.3 |
| `dqn1` | **DQN1**: CleanRL DQN, replay 1, batch 1, update every step, hard target copy every 1000 steps; reward-sign clipping and /255 on Atari | arXiv v3 App. E.1/E.3 |
| `sac1` | **SAC1**: CleanRL SAC, replay 1, batch 1, twin critics + Polyak targets, auto-entropy, actor lr = 0.3·critic lr | arXiv v3 App. E.1/E.4 |
| `ppo1` | **PPO1**: CleanRL PPO, rollout 1, 1 minibatch, 1 epoch, 64×64 tanh, gymnasium obs/reward normalization clipped to ±10 | arXiv v3 App. E.1/E.4 |
| `sac` | CleanRL SAC defaults (replay 1e6, batch 256): the batch reference | CleanRL |
| `random` | uniform random policy (normalization anchor) | — |

Follow-up streaming methods (implemented and smoke-tested; not yet replicated against
the papers' curves). "Inferred" choices where a paper leaves details open are listed in
each preset's header comment.

| Preset | Algorithm | Source of every default |
|---|---|--- |
| `qrc_lambda` | **QRC(λ)**: Watkins gradient-TD Q(λ) with an h net and TDC correction, SGD (α_q 1e-4, α_h 1e-5), weight regularizer β=1 (`beta_reg: 0` → QC(λ)) | esraaelelimy/gtd_algos; arXiv 2507.09087 |
| `q_lambda_fsd`, `qrc_lambda_fsd` | **Q(λ)-FSD / QRC(λ)-FSD**: per-parameter FSD step sizes inside the traces, trace cut before adding an exploratory step, output regularizer | arXiv 2611.29178 Alg. 5/6 (no code) |
| `ac_lambda_fsd`, `arc_lambda_fsd` | **AC(λ)-FSD / ARC(λ)-FSD**: FSD actor-critic, untraced EMA entropy bonus; ARC uses a TDRC(λ) critic | arXiv 2611.29178 Alg. 2/4 (no code) |
| `intentional_q`, `intentional_ac` | **Intentional updates**: RMSProp-preconditioned trace step with α = η/√(σ̄⟨z,ρz⟩), adaptive δ clipping, actor δ normalization (`intentional` / `intentional_policy` operator presets) | sharifnassab/Intentional_RL; arXiv 2604.19033 |
| `aq_lambda` | **AQ(λ)**: Q(λ) with an RMS (decay γλ) of the gradient outside the trace, δ clipped to ±1 (`aq_lambda` operator preset) | "Revisiting Adam for streaming RL" Alg. 1 (no code) |
| `stream_dqn_adam`, `stream_c51_adam` | **Streaming DQN / C51**: one-sample Q-learning (SmoothL1 or C51 cross-entropy, 200 atoms) with Adam β=(0.999, 0.999), no replay or target net | same paper, Table 2 |
| `avg` | **AVG**: one-sample SAC-like actor-critic, penultimate normalization, σ_δ-scaled TD loss, Adam; per-task hyperparameters (paper Table 6) | gauthamvasan/avg; arXiv 2411.15370 |
| `s2ac`, `sdac` | **S2AC / SDAC**: single Q critic by ObGD + traces, actor by Adam without traces; S2AC entropy α = α0/σ_r, SDAC target-policy noise | arXiv 2603.08588 Alg. 5/6 (no code) |

New methods proposed in this repository. They are **unvalidated**: the update rules are
unit-tested, but there are no tuned hyperparameters and no benchmark results.

| Preset | Algorithm | Status |
|---|---|---|
| `q_lambda_bmg`, `ac_lambda_bmg` | **BMG** (bounded max + guard): FSD with the RMS step-size statistic replaced by a leaky max of \|g\| with a per-layer floor (so \|P g\| ≤ 1 per weight) and an NLMS guard (first-order change of the prediction ≤ `eta_n`·\|δ\|), in FSD's ordinary accumulating trace; lr 1e-3 (`bmg` operator preset). All other settings are the FSD presets'. | New, unvalidated; the redesign of TO-BIT after its H100 screen ([framework §2.3.1](docs/unified_framework.md)). The lr was chosen from CPU pilots on two of the screen's tasks, and in those pilots FSD at lr 2e-4 to 3e-4 matched it, so it must be compared with FSD at several lr, not only at 1e-4. The claim under test is a wider usable lr range, not a higher return. |
| `q_lambda_fsd_guard`, `ac_lambda_fsd_guard` | **FSD + guard**: the FSD presets with the NLMS guard added and nothing else changed, lr included (`fsd_guard` operator preset; bit-identical to FSD while the guard does not bind). | New, unvalidated. The control that separates the guard from BMG's max statistic; to be run at lr 1e-4 and, by override, at 1e-3 and 3e-3. |
| `q_lambda_tobit`, `ac_lambda_tobit` | **TO-BIT** (ablation only): BMG's inner stage at lr 1e-4 inside a *dutch* trace, plus the true-online correction dV = f_θ(x_t) − f_old on the critic (`tobit` / `tobit_rms` operator presets). Presets unchanged since the screen. | Screened negative on the H100 (Q: 2 wins, 4 losses of 8 tasks against `q_lambda_fsd`; AC: 1 win, 4 losses). The losses are attributed to the step size (the max statistic gives a 4–8× smaller update than FSD at equal lr); the dutch trace and dV showed no effect in CPU pilots at either lr. With linear features the rule equals the online λ-return algorithm (van Seijen et al. 2016), which stays unit-tested as an operator option (`tests/test_tobit.py`). No longer proposed as a method. |
| `diff_stream_q`, `diff_stream_ac` | **Differential Stream Q(λ)/AC(λ)**: reward centering for episodic tasks, learned bias b with terminal uncentered value 0 (`reward_center_eta`, any stream_q/stream_ac preset) | arXiv 2605.04368 (no code) |
| `popart_stream_q`, `popart_stream_ac` | **PopArt Stream Q(λ)/AC(λ)**: the Differential paper's baseline; PopArt-normalized Q/V head (output-preserving rescale of the head and its trace), no reward scaling, β = 3e-4 inferred (`popart_beta`, any stream_q/stream_ac preset) | arXiv 2605.04368 Sec. 5 (no details; standard PopArt) |

Suite blocks marked "not in the paper" use generic, untuned settings.

A suite in a preset may set per-task values under `envs: {<env_id>: {agent: ...}}`
(used by `avg` and `s2ac`).

### Benchmarks (`configs/suites/`)

| Suite file | Tasks |
|---|---|
| `minatar5.yaml` | the 5 MinAtar games |
| `mujoco10.yaml`, `dmc40.yaml` | the 50 continuous-control tasks of stream-x v3 (Table 2) |
| `atari58.yaml` | the 58 Atari games of stream-x v3 (Table 2), `NoFrameskip-v4` |
| `classic3.yaml`, `dev5_control.yaml` | cheap development sets |

### Code layout

```
usrl/
  core/
    agent.py       Agent base: preprocessing and the ONE update template (signal -> terms -> operator -> next action)
    signals.py     block 1: backups (max, sampled, expected), value maps (differential, PopArt), the TD error
    operator.py    block 3: the five-stage update operator; every optimizer is a preset of it
  agents/
    q.py               stream_q, stream_c51        action values, discrete actions
    actor_critic.py    stream_ac                   state-value critic, likelihood-ratio actor
    q_actor_critic.py  stream_rac, avg, s2ac       action-value critic, reparameterized actor
    gradient_td.py     stream_qrc, stream_arc      critics with a gradient-TD correction (helper net h)
    baselines.py       dqn, sac, ppo, random       reference agents outside the framework
  nets.py          MLP / MinAtar CNN / Atari CNN, parameter-free LayerNorm, sparse and orthogonal inits
  normalizers.py   observation normalization and reward scaling (2024, 2026, gymnasium variants)
  envs/            GPU-native environments, the EnvPool ALE adapter, and reference CPU environments
  runner.py        training loop: vmapped over seeds, one jitted call per env step, checkpoint/resume
  slurm.py         sweep expansion -> Slurm job arrays (or local pool); skips finished jobs
  analysis/        loading, run scores, normalization, IQM/median/mean/PoI with bootstrap CIs, plots
configs/methods/   one YAML per method      configs/suites/  task lists      sweeps/  experiment definitions
tests/             components vs. NumPy ports of the official code; agent semantics; closed-form checks;
                   `pytest -m smoke` runs every preset on every suite it supports
```

28 of the 33 presets are configurations of five agent classes; a preset reads as a list
of the framework's choices:

| Preset | Agent | What distinguishes it in the YAML |
|---|---|---|
| `stream_q_2026` / `_2024` | `stream_q` | `act_first: true/false`, operator `streaming_v3` / `obgd` |
| `stream_sarsa_*` | `stream_q` | `backup: sampled` |
| `q_lambda_classic`, `q_learning` | `stream_q` | operator `sgd`, no normalization, dense init |
| `intentional_q`, `aq_lambda`, `q_lambda_fsd` | `stream_q` | operator `intentional` / `aq_lambda` / `fsd` |
| `q_lambda_bmg`, `ac_lambda_bmg`, `q_lambda_fsd_guard`, `ac_lambda_fsd_guard` | `stream_q` / `stream_ac` | operator `bmg` / `fsd_guard` (inner stages `bmax_nlms` / `rms_nlms`; ordinary trace) |
| `q_lambda_tobit`, `ac_lambda_tobit` | `stream_q` / `stream_ac` | operator `tobit` (`trace: dutch`; the agent then caches f_old and passes dV) |
| `stream_dqn_adam` | `stream_q` | operator `adam` with `error: clip` (= Smooth-L1), no trace |
| `diff_stream_*`, `popart_stream_*` | `stream_q` / `stream_ac` | `reward_center_eta` / `popart_beta` |
| `stream_ac_*`, `iac`, `ac_lambda_classic`, `intentional_ac`, `ac_lambda_fsd` | `stream_ac` | operators; `entropy: trace/ema` |
| `stream_rac_2026`, `avg`, `s2ac`, `sdac` | `stream_rac`, `avg`, `s2ac` | policy parameterization, operators |
| `qrc_lambda`, `qrc_lambda_fsd`, `arc_lambda_fsd` | `stream_qrc`, `stream_arc` | gradient-TD critic step |

`dqn1` with a 10k buffer reaches ≈365 on CartPole in 60k steps.

## Design

* **One seed = one independent learner.** Each seed has its own environment,
  parameters, optimizer traces and normalizer statistics. Seeds are batched with
  `jax.vmap` for throughput only; nothing is shared between them.
* **Agents are pure functions of an explicit state.** The runner calls
  `observe → update → (reset_obs → act)` for each step (see `core/agent.py`).
* **Every streaming method runs the same `update`.** `Agent.update` is one template:
  build the transition, compute the signal (TD error and trace-cut rule), build one
  term per estimator (a gradient and the signal that multiplies it), apply each
  estimator's operator, choose the next action. A method only fills in those hooks, so
  two methods can be compared hook by hook, and a breakpoint or a log line in the
  template covers all of them. Every method logs `abs_td`, `value` and, per estimator,
  `<name>_step_size` and `<name>_trace_l1`.
* **Everything a paper changed is a config key**, not a fork: `backup`, `act_first`,
  `trace_cut`, `optimizer` (+ stage overrides), `init`, `reward_scaling`,
  `time_feature`, `bootstrap_on_truncation`, `obs_norm_shared_axis` / `obs_norm_mode`.
  Ablations are one-line overrides; see `sweeps/ablation_2026_minatar.yaml`.
* **Results are plain CSV/JSON** (`config.json` with git commit and Slurm IDs,
  `episodes.csv`, `diagnostics.csv` with interval means of TD error, step sizes,
  entropy, …, and `status.json`), so any analysis tool can read them.

## Building a new method

Ordered from least to most code. Each recipe is checked by the smoke test
(`pytest -m smoke -k <preset>`) once the preset exists.

**1. A new combination: YAML only.** Every stage of the update operator can be set from
a preset or the command line. FSD's per-weight scale inside the trace with ObGD's
overshoot bound and δ clipping, on Stream Q(λ):

```bash
usrl-run --method stream_q_2024 --env MinAtar/Breakout-v1 --seeds 0-3 \
    --set agent.optimizer=fsd --set 'agent.optimizer_kwargs={lr: 1.0, glob: {kind: obgd, kappa: 2.0}, error: [{kind: clip, c: 1.0}]}'
```

Other one-line changes: `agent.backup=expected`, `agent.act_first=false`,
`agent.trace_cut=before`, `agent.popart_beta=3e-4`, `agent.reward_center_eta=1.0`,
`agent.entropy=ema`, `agent.q_optimizer=intentional` on `stream_rac_2026`.

**2. A new step-size rule: one function in `core/operator.py`.** A stage is
`make(**kwargs) -> (init(params), apply(state, ctx))`; `ctx` holds the gradient `g`,
signal `delta`, trace `z`, raw update `u`, outer scale `D`, step count `t`.

```python
@register(GLOBAL, "my_bound")                 # INNER / OUTER / GLOBAL / ERROR
def my_bound(kappa: float = 2.0):
    def apply(state, ctx):
        return state, 1.0 / (1.0 + kappa * jnp.abs(ctx["delta"]) * _l1_div(ctx["z"], ctx["D"]))
    return _no_state, apply
```

Use it with `optimizer_kwargs: {glob: {kind: my_bound}}` in any preset, for any estimator.
A stage can log scalars by writing them into `ctx["diag"]`; they appear in
`diagnostics.csv` as `<estimator>_<name>`.

The guarded inner stages (`bmax_nlms`, `rms_nlms`) take `guard: hard | smooth | none`
(`none` keeps the scale and still logs the guard's diagnostics; write `none`, since YAML
reads a bare `off` as false) and log `*_guard_n`, the first-order relative change of the
prediction n = lr·⟨g, P̄ g⟩, and `*_guard_bind`, the share of steps with n > `eta_n`.
`*_trace_l1` is logged for every operator and should be reported whenever two operators
are compared at "the same" lr: the update is lr·δ·z, and at equal lr the trace of `bmg` is
4–8× smaller in L1 than the trace of `fsd`.

BMG and FSD + guard (new, unvalidated) are the 2×2 {RMS, max} × {guard, none} around
FSD, to be run at more than one lr, each lr as its own job:

```bash
for lr in 1.0e-4 3.0e-4 1.0e-3 3.0e-3; do
  usrl-run --method q_lambda_fsd       --env MinAtar/Breakout-v1 --seeds 0-4 --set agent.optimizer_kwargs.lr=$lr   # RMS
  usrl-run --method q_lambda_fsd_guard --env MinAtar/Breakout-v1 --seeds 0-4 --set agent.optimizer_kwargs.lr=$lr   # RMS + guard
  usrl-run --method q_lambda_bmg       --env MinAtar/Breakout-v1 --seeds 0-4 --set agent.optimizer_kwargs.lr=$lr   # max + guard
  usrl-run --method q_lambda_bmg       --env MinAtar/Breakout-v1 --seeds 0-4 --set agent.optimizer_kwargs.lr=$lr \
      --set agent.optimizer_kwargs.inner.guard=none                                                               # max
done
```

The trace itself has one option, `optimizer_kwargs: {trace: dutch}` (inside-placement
operators only), with the true-online correction dV supplied by the agent
(`agent.dv_correction=false` keeps the dutch trace without dV). It is what
`q_lambda_tobit` / `ac_lambda_tobit` add on top of `bmg`; after the H100 screen it is an
ablation, run as `--method q_lambda_tobit --set agent.optimizer_kwargs.lr=1.0e-3`. Its
diagnostics are `*_k`, `*_k_lo`, `*_k_hi` (clip of k at 0 and at 1/γλ), `*_abs_dv`,
`*_dv_bind`, `*_dv_ratio` (\|dV\|/\|δ\|, capped at 1000) and `*_dv_gt_1pct` (the share of
steps with \|dV\| > 0.01·\|δ\|; above 0.5 means the median ratio exceeds 0.01).

**3. A new Bellman operator: one function in `core/signals.py`.**

```python
@register_backup("softmax")
def backup_softmax(q2, a2, eps):              # q2 = Q(s′, ·)
    return jnp.sum(jax.nn.softmax(q2) * q2)
```

Then `agent.backup=softmax`. A new target normalization is a branch in `td_error`,
which `stream_q`, `stream_ac` and the Q-critic actor-critics all call.

**4. A new architecture: `nets.make_netdef`.** Add an `arch` name there; every agent
builds its networks through `Agent.make_net`, so `agent.arch=<name>` selects it.

**5. A new estimator or signal: subclass an agent and override one hook.**

```python
# usrl/agents/my_method.py   (import it in agents/__init__.py)
@register_agent("my_q")
class MyQ(StreamQ):
    def signal(self, state, tr, a2, key):                 # block 1: change δ or the trace-cut rule
        state, sig = super().signal(state, tr, a2, key)
        return state, sig._replace(delta=jnp.tanh(sig.delta))

    def terms(self, state, tr, sig, key):                 # block 2: change what each estimator follows
        return state, {"q": Term(sig.aux, sig.delta, sig.reset, sig.rho)}, {}
```

`self.add(name, self.make_net(heads), self.make_op(name))` in `__init__` declares another
estimator; its parameters appear in `state[name]`, and `terms` decides what it learns from.
Preprocessing, initialization, the value maps and logging are inherited.

## Fidelity to the official implementation

Checked by `pytest` (43 tests; the baseline checks are in `tests/test_baselines.py`). Each of the following matches a NumPy
transcription of the official PyTorch code to about 1e-10:

- ObGD, AdaptiveObGD and StreamingOptimizer, including resets and multiple parameter groups
- Welford normalization, with and without shared frame statistics
- Both reward-scaling variants
- ERK layer sparsities and per-row zero counts
- LayerNorm semantics
- Q(λ) trace resets and ε-counter behaviour at episode ends
- The `AddTimeInfo` lag
- Adam (both β₁ = 0.9 and 0) against the `torch.optim.Adam` update rule
- gymnasium `RunningMeanStd`/`NormalizeObservation` and `NormalizeReward`, compared
  directly with gymnasium's own classes
- DQN/SAC update timing (`learning_starts`, target sync), SAC action rescaling, and
  PPO1's one-epoch identity (ratio = 1, so the clipping coefficient cannot change an update)

Known differences:

1. **Random number streams differ** (JAX instead of torch/NumPy), so replication is
   statistical, not bitwise.
2. **Atari runs in float32 by default.** The official 2026 Atari scripts use float64.
   `--set x64=true` restores it at roughly 3× the cost.
3. **Library versions are newer** than the official `requirements.txt`: gymnasium 1.x
   vs 0.29, ale-py 0.12 vs 0.8, mujoco 3.x vs 2.3.7. MuJoCo `-v4` dynamics and ALE
   behaviour can shift slightly across versions. Pin the old versions if you need
   exact parity.
4. **The Atari wrappers and DMC adapter are re-implemented here** (stable-baselines3
   semantics; no shimmy). DMC observations are flattened in key order.
5. **The 2024 Atari scripts reset traces only on `terminated`.** Here traces also
   reset on truncation. This only matters if you add an Atari time limit, which the
   official setup does not have.
6. **Atari episode length is counted in frames,** as in the official scripts.
   Returns are full-game scores, even though the agent sees a termination at each
   life loss.
7. **The batch baselines are JAX ports of CleanRL,** not CleanRL itself. Network
   initialization follows PyTorch defaults (orthogonal for PPO), and the losses,
   update order and Adam rule match. DQN1 on Atari uses this repository's Atari
   wrappers, plus reward-sign clipping and /255 inside the agent, as in the paper.
8. **PPO is implemented only for one-transition rollouts.** Longer rollouts need a
   multi-epoch update every `num_steps` steps, and `vmap` over seeds would run it on
   every step. The PPO (2048) batch reference of Fig. 1b is therefore not included.

No full-scale replication has been run yet. The table below is what to expect
once it is.

## Historical throughput and resources (CPU reference runner)

Agent update throughput measured on this development container. Environment stepping
is extra (Atari ≈ 0.7 ms per agent step).

| Workload | Best layout | Seed-steps/s |
|---|---|---|
| MuJoCo/DMC Stream-AC (MLP 128×2) | 10 seeds vmapped, 1–2 cores | ≈ 8,000 |
| MinAtar Stream-Q (CNN) | 10 seeds vmapped, 4 cores | ≈ 2,000 |
| Atari Stream-Q (CNN) | **1 seed per core** (vmapping does not help) | ≈ 480 |
| Atari DQN1, including env | 1 seed per core | ≈ 360 |
| MuJoCo SAC1 / PPO1 / IAC, including env | 10 seeds vmapped, 1 core | ≈ 960 / 6,900 / 4,900 |

Rough cost of the full stream-x v3 protocol at 30 seeds:

- **MinAtar:** about 1 day per game on a 4-core job.
- **Control:** a few hours per task.
- **Atari:** about 40 core-hours per (method, game, seed), i.e. ≈ 70k core-hours
  per method for 58 games × 30 seeds.

- **Streaming baselines** (single-core measurements above): tuning ≈ 2.6k / 0.4k / 0.5k
  core-hours for SAC1 / PPO1 / IAC and ≈ 13k for DQN1; the 30-seed final runs
  ≈ 2.2k / 0.3k / 0.4k core-hours for SAC1 / PPO1 / IAC and ≈ 70k for DQN1.

The sweep files encode these layouts.

## Roadmap

1. Run `sweeps/replicate_2026_minatar.yaml` and `replicate_2026_control50.yaml`,
   compare against the v3 paper's curves, then Atari.
2. Run the baseline tuning sweeps, then `baselines_control` / `baselines_atari`.
   Still to add: Stream TD(λ) prediction, and PPO with long rollouts.
3. Follow-up methods are implemented (table above) and share one code structure.
   Next: replicate each against its paper's curves.
4. Add long non-stationary task streams (switching tasks or dynamics) for plasticity
   studies.

## Author

Qingyuan Wu (<qingyuanwu4work@gmail.com>)

## Additional GPU task suites

The training runner supports the following symbolic or state-based tasks. Each uses
the upstream JAX transition and a flat observation for the MLP. The manifests in
`configs/suites/` can be passed as the `envs` field of a sweep.

| Suite manifest | Tasks | Action space | Compatible presets (including random) |
| --- | --- | --- | ---: |
| `gpu_bsuite.yaml` | Catch, DiscountingChain, DeepSea (Gymnax) | Discrete | 27 |
| `gpu_craftax.yaml` | Craftax Classic Symbolic | Discrete | 27 |
| `gpu_navix.yaml` | DoorKey 5×5, full-grid symbolic observation | Discrete | 27 |
| `gpu_kinetix.yaml` | Weak thrust, one-wheel car | Continuous | 17 |

The [method and suite matrix](#method-and-suite-support) lists the individual presets.
The learning presets use a 500,000-step budget and the random anchor uses 100,000 steps.
New discrete configurations use the corresponding classic-control MLP settings;
continuous configurations use the generic MuJoCo settings. The production presets preserve each task’s episode limit. These are initial USRL settings for the new tasks.

All 98 compatible method–suite pairs passed short training on an NVIDIA H100 80GB HBM3.

The H100 check uses the production runner, seed 0, 32 transitions, a log interval
of 16 and an eight-step episode cap. Each method runs on one representative task
per compatible suite: DeepSea, Craftax Classic Symbolic, DoorKey 5×5 or Weak
Thrust. The check requires completion, at least four finished episodes, finite
returns and diagnostics, and an empty divergence record. For the batch SAC
reference only, the check overrides `agent.learning_starts=4` so it exercises
both critic and actor updates within 32 steps. The production SAC preset retains
its 5,000-step warm-up.

Install the optional dependency for the selected suite alongside CUDA-enabled JAX, e.g. `pip install -e '.[gpu,craftax]'`.
With the corresponding suite dependencies installed, run:

```bash
usrl-run --method stream_q_2026 --env Navix/Navix-DoorKey-5x5-v0 --seeds 0-2
usrl-run --method stream_ac_2026 --env Kinetix/s/h0_weak_thrust --seeds 0-2
```

Each Kinetix ID loads one fixed upstream level. The separate
`gpu_kinetix_heldout.yaml` manifest reserves `s/h1_thrust_over_ball` for evaluation.
A training run on that ID fits a new learner. A transfer score requires applying
the trained policy with updates disabled.

## Acknowledgments and references

USRL independently implements the Stream-X methods of Elsayed, Lupu, Vasan and Mahmood. Their code supplies the default hyperparameters and the PyTorch learner used in the Breakout comparison above. Both implementations in that figure use the same Gymnax environment. Please cite the original method and environment alongside USRL when reporting results.

| Contribution | Reference |
|---|---|
| Stream-X algorithms and training recipes | Elsayed et al., *Streaming Deep Reinforcement Learning Finally Works* (2024, revised 2026). [Paper](https://arxiv.org/abs/2410.14606v3) · [Official implementation used here, CC BY-NC 4.0](https://github.com/mohmdelsayed/streaming-drl/tree/9326fc3e23a401f28087ae2e41b635888740586b) |
| Breakout task design | Young and Tian (2019), *MinAtar: An Atari-Inspired Testbed for Thorough and Reproducible Reinforcement Learning Experiments*. [Paper](https://arxiv.org/abs/1903.03176) |
| GPU implementation of MinAtar Breakout | Robert T. Lange, *Gymnax*. [Software and citation](https://github.com/RobertTLange/gymnax) |
| GPU physics and HalfCheetah environment | Freeman et al. (2021), *Brax: A Differentiable Physics Engine for Large Scale Rigid Body Simulation*. [Paper](https://arxiv.org/abs/2106.13281) |
| AVG | Vasan et al. (2024), *Deep Policy Gradient Methods Without Batch Updates, Target Networks, or Replay Buffers*. [Paper](https://arxiv.org/abs/2411.15370) |
| QRC(λ) | Elelimy et al. (2025), *Deep Reinforcement Learning with Gradient Eligibility Traces*. [Paper](https://arxiv.org/abs/2507.09087) |
| Intentional updates | Sharifnassab et al. (2026), *Intentional Updates for Streaming Reinforcement Learning*. [Paper](https://arxiv.org/abs/2604.19033) |
| FSD step sizes | Elelimy and White (2026), *On Adaptive Step Sizes for Eligibility Traces in Deep Reinforcement Learning*. [Paper](https://arxiv.org/abs/2611.29178) |

We also thank the projects that informed our experiments with GPU-resident training and parallel execution. [PureJaxRL](https://github.com/luchris429/purejaxrl) · [PureJaxQL](https://github.com/mttga/purejaxql) · [FlashRL](https://github.com/codingfisch/flashrl) · [PufferLib](https://github.com/PufferAI/PufferLib)

## Citation

If you use USRL in your research, please cite the [USRL repository](https://github.com/QingyuanWuNothing/USRL).

```bibtex
@misc{wu2026usrl,
  author = {Wu, Qingyuan},
  title  = {{USRL}: Unified Streaming Reinforcement Learning},
  year   = {2026},
  url    = {https://github.com/QingyuanWuNothing/USRL},
  note   = {GitHub repository}
}
```
