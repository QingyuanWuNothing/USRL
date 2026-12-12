# Device-side Stream Q(λ) experiment

Five seeds (0–4), 30,000 steps each, one NVIDIA H100 80GB HBM3 per pair. Each fresh training process uses the same saved weights, USRL agent, resolved hyperparameters, JAX precision settings and discount/trace rules as the corresponding Gymnasium baseline. The two device variants alternate order across seeds. The Gymnasium/PyTorch and Gymnasium/USRL traces are the previous measured runs. Hardware model and budget match, but those baselines ran in earlier allocations.

The JAX environment implements forward Euler dynamics in float32. Gymnasium uses float64 internal physics and exposes float32 observations. We precompute its PCG64 reset sequence for each seed and transfer it once. Fixed-action checks cover observations, rewards, termination, time-limit truncation, simultaneous termination/truncation, and reset sequence. Boundary cases set the time-limit counter to 999. The training code passes the final, pre-reset observation into the USRL TD update, then initializes the next episode. Like the original 2026 preset, it samples the next action with pre-update parameters on ordinary steps.

Both new paths compile the same function, including the physics, normalization, single-transition parameter update, and conditional reset. One invokes it from Python per step with GPU-resident state and asynchronous dispatch. The other uses three 256-step scans and one 232-step scan per 1,000-step measurement interval. The learner updates after every transition. Both paths maintain an on-device diagnostic buffer, synchronize and check learner finiteness every 1,000 steps, and write episode returns and diagnostics. Comparisons against the historical Gymnasium runner include changes to host orchestration and diagnostics. The two new arms isolate dispatch granularity more directly.

All elapsed times start immediately before the child interpreter launches and include imports, device initialization, compilation and final process exit. Queue time, dependency unpacking and the parity check are excluded. The first 1,000-step milestone includes startup and training. Steady throughput uses steps 5,000–29,000. The target metric uses a trailing 3,000-step mean online return of at least 900 at three consecutive 1,000-step checkpoints. The summary retains both the first crossing in the qualifying streak and the third (confirmation) checkpoint. Runs without such a streak are marked missing.

Submit on IRIDIS X from the deployed USRL checkout with the original five weight files and run metadata present:

```bash
d="$PWD/comparisons/cartpole_streamq/device"
sbatch --array=0-4 --cpus-per-task=2 --mem=48G --time=00:25:00 \
    --output="$d/job-%A-%a.log" tools/iridisx.sbatch "$d/job.sh"
```

Run `python analyze.py` in this directory to regenerate the PNG, PDF and per-seed CSV.

## Observed results

All five paired H100 jobs in array 2579588 completed. Across the 1,500 fixed-action validation transitions, the maximum absolute observation error was 8.35e-7 or less. Reward and boundary flags matched in all checks. For each training seed, the single-step and scan arms produced byte-identical episode CSVs and 1,000-step diagnostic CSVs.

| Implementation | First 1k (mean s) | 30k (mean s) | Steady steps/s | Confirmed 900 (median s) | Last 5k return (mean ± seed SD) |
|---|---:|---:|---:|---:|---:|
| Official PyTorch / Gymnasium | 3.34 | 38.66 | 835 | 24.73 | 951.9 ± 78.6 |
| Prior USRL / Gymnasium | 5.80 | 22.54 | 1,763 | 17.24 | 970.7 ± 52.8 |
| Device CartPole / per-step dispatch | 4.61 | 11.79 | 4,227 | 7.47 | 842.3 ± 278.6 |
| Device CartPole / scan blocks | 6.51 | 9.08 | 13,151 | 7.76 | 842.3 ± 278.6 |

All five seeds in all four arms met the three-checkpoint target. The two device arms both had a late drop on seed 4 (final-window mean 347.9). Reaching the threshold earlier therefore does not establish equal end-of-run stability to the Gymnasium baseline. The runs isolate scan scheduling within the device backend; they do not isolate the cause of the learning-trajectory difference across backends.
