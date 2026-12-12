# Cold compilation of the Stream AC training block

Stream AC and Stream SARSA take one environment step and update one learner inside the same JAX training loop. We compared them on JAX/CartPole-v1 with one NVIDIA H100 80GB HBM3 per process, JAX 0.7.2, 10,000 transitions, 250-step blocks, one log every 1,000 steps and a final checkpoint. Each timing uses a fresh interpreter with the JAX persistent compilation cache disabled. Seeds 0, 1 and 2 run separately. Both AC variants use the same method preset, mathematical update, action sampling and training hyperparameters.

## Locating the cost

| Training graph | JAX lowering (s) | XLA backend compilation (s) | Synchronized execution of 10,000 steps (s) |
| --- | ---: | ---: | ---: |
| Stream AC | 0.40 | 55.86 | 1.50 |
| Stream AC with actor gradient boundary | 0.40 | 6.90 | 1.47 |
| Stream AC with critic gradient boundary | 0.39 | 58.24 | 1.62 |
| Stream SARSA | 0.32 | 1.94 | 0.87 |

Values are medians over the three seeds. The probe times lowering and compilation of the training block separately and synchronizes each block before recording execution time. Each run compiled one block signature. A fourth fresh process per arm records XLA pass timers for seed 0. [Individual timings](timings.csv) · [Fusion pass timings](fusion.csv).

XLA spent 51.08 s in `priority-fusion` for the original AC graph, 4.48 s with the actor boundary, 53.96 s with the critic boundary and 0.46 s for SARSA. The actor boundary removed about 47 s from that pass. This accounts for most of the observed difference in backend compile time.

## Framework implementation

The shared estimator update in `Agent.apply` accepts an optional `gradient_barrier`. Set it to the estimator name to apply `jax.lax.optimization_barrier` to its gradient immediately before the update operator. This limits how XLA can fuse operations across the gradient. The boundary stays inside the JIT-compiled GPU computation and preserves the interaction and update order. For the measured configuration, use:

```sh
usrl-run --method stream_ac_2026 --env JAX/CartPole-v1 --seeds 0 \
  --total-steps 10000 --set agent.gradient_barrier=pi
```

The Stream AC 2026 CartPole preset now selects this option by default. Pass `--set agent.gradient_barrier=null` to reproduce the original graph. Different estimators and compiled graphs can respond differently, as shown by the critic control. No warm-cache timing or long-horizon learning comparison was performed in this experiment.

## Production CLI verification

Median cold process time fell from 65.09 s to 13.92 s (4.68×). The three paired runs saved 49.88, 51.03 and 51.17 s. Episode returns, lengths and completion steps matched byte-for-byte for each seed. Diagnostics and the full carried training state and accumulators matched at `rtol=1e-5, atol=1e-6` for floating-point values and exactly for integer state. The largest absolute final-state difference was 9.54e-6. [CLI timings](cli.csv) · [Paired numerical checks](equivalence.csv).

## Reproduction

On IRIDIS X, submit `sbatch comparisons/ac_compile/probe.sh` (measured array 2580895) and `sbatch comparisons/ac_compile/confirm.sh` (2580904). The first isolates actor and critic gradient boundaries at term construction. The second runs the regular CLI with the shared framework option explicitly disabled or set to `pi`, measuring interpreter launch through exit. Each seed's CLI pair uses the same allocated GPU, alternating which variant runs first by seed. Both timers exclude Slurm queuing and unpacking the cluster Python environment.

From the repository root, aggregate the two result directories using the USRL training Python environment:

```sh
python -m comparisons.ac_compile.summarize results/ac-compile/2580895 \
  results/ac-compile/2580904 comparisons/ac_compile
```

## Cross-method default selection

On CartPole we screened Stream AC 2024, Intentional AC, classic AC(λ), Stream Q 2026 and Stream SARSA 2026. For actor-critics the candidate boundary is the actor gradient (`pi`). For value-based methods it is the action-value gradient (`q`). Each of the 15 method/seed pairs ran both configurations sequentially on one allocated H100. Both arms used the production operator path with the timing probe, in fresh interpreters with the persistent cache disabled. The seed, task, learner count, update count, hyperparameters, logging and checkpoint schedule were fixed within each pair.

The original screening criteria included a median reduction of at least 10% in both backend compilation and measured cold wall time, improvement in cold wall time in every pair, and at most a 5% increase in median synchronized execution time. We also checked all three seeds for identical episode logs and diagnostic and final-state agreement with the tolerances above. All six measured CartPole presets now enable the tested boundary by default. The results below retain the original timing and numerical checks. Run `sbatch comparisons/ac_compile/cross_method.sh` and aggregate with `python -m comparisons.ac_compile.cross_summary /scratch/$USER/usrl-ac-cross/ARRAY_ID cross_method.csv`.

| CartPole method | Cold probe wall seconds, off → on | Execution seconds, off → on | Default |
| --- | ---: | ---: | --- |
| Classic AC(λ) | 9.95 → 8.70 | 1.264 → 1.140 | Actor boundary. All three final states matched exactly. |
| Stream AC 2024 | 30.03 → 17.06 | 1.611 → 1.563 | Actor boundary. All episode logs matched. Some final learner values exceeded tolerance in each seed. |
| Intentional AC | 29.01 → 19.30 | 2.177 → 1.950 | Actor boundary. Episode logs differed for all three seeds. |
| Stream Q 2026 | 8.72 → 8.68 | 0.913 → 0.942 | Q boundary. Small cold-time difference and slower execution. |
| Stream SARSA 2026 | 8.66 → 8.73 | 0.876 → 0.938 | Q boundary. Slower execution. |

Times are medians. The measured wall interval includes the profiling interpreter, imports, compilation, synchronized execution and output. Array 2581134 supplied ten complete pairs. Shared-storage quota interrupted five pairs. Allocation 2581185 repeated both arms of those pairs using node-local storage (classic AC seed 2, Stream Q seed 2, all three SARSA seeds). Only complete pairs enter the table. Within each pair the storage destination was identical. [Timing and numerical checks by seed](cross_method.csv).

The defaults apply to CartPole only. A run may resume an older checkpoint with the new fusion setting because the checkpoint schema and learner hyperparameters match. To continue with the old compilation graph, pass `--set agent.gradient_barrier=null`.
