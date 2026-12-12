# Paired Stream Q(λ) pilot on CartPole-v1

The comparison uses the authors' 2026 Stream Q implementation at [9326fc3](https://github.com/mohmdelsayed/streaming-drl/tree/9326fc3e23a401f28087ae2e41b635888740586b) and the USRL `stream_q_2026` preset. The USRL learner and runner come from commit `d02d6b161431cea8fcc0fa96a374c94319d4c8db`.

## Protocol

| Setting | Both implementations |
|---|---|
| Task and budget | Gymnasium 1.2.3 CartPole-v1, custom 1,000-step episode cap, 30,000 transitions per seed |
| Pairing | Environment and learner seeds 0–4, same six initial weight/bias arrays in each pair |
| Network | 4–128–128–2 MLP, leaky ReLU, non-affine layer normalization, 95% target ERK sparsity |
| Learning | Online Stream Q(λ), one update per transition, α=0.0003, γ=0.99, λ=0.8, β=0.99995 |
| Exploration | ε decays linearly from 1.0 to 0.01 in 6,000 steps and then stays at 0.01 |
| Input and target | Online observation normalization, discounted-return reward scaling, bootstrap on time-limit truncation |
| Numeric settings | Float32, NumPy 1.26.4, full-precision matmul requested |
| Resources | One H100 80GB HBM3, two allocated CPU cores and 48 GiB host memory per pair, one environment and seed per process |

The PyTorch initializer supplies each seed's weights. The official run asserts bitwise equality to those weights after moving to CUDA. USRL injects them before creating its optimizer state. The two libraries retain their native exploration random-number generators, so identical seeds do not imply identical action sequences. The pilot shortens the original 500,000-step budget and scales the exploration period proportionally.

The adapter in `trial.py` moves the official network and input tensors to CUDA and reads Gymnasium's scalar episode return. The upstream optimizer and learning loop are retained. The two runs execute sequentially inside each Slurm allocation. Official runs first on seeds 0, 2 and 4. USRL runs first on seeds 1 and 3. Each run starts a fresh process with JAX's persistent compilation cache disabled.

## Measurements

- **Performance** is online, exploratory raw episode return. At each 1,000-step boundary the plot averages completed episodes ending in the trailing 3,000 steps separately for each seed, then averages seeds equally. Early windows start at step zero. The final table uses episodes ending in steps 25,001–30,000.
- **Stability** is the between-seed sample standard deviation (denominator 4). Each learner also checks for non-finite state every 1,000 steps. Panel B also measures within-run consistency as the sample SD of completed episode returns in each trailing window, computed independently per seed. Shading in every panel represents between-seed dispersion.
- **Wall-clock** starts immediately before launching the training interpreter and ends after process exit. It includes Python imports, agent initialization, compilation, stepping, learning and native logging. Queue time, dependency extraction, shared-weight preparation and the harness's GPU preflight are excluded. Timings at intermediate boundaries are captured on entry to the next environment step, once the action is available on the host. Steady-state throughput uses the interval from 5,000 to 29,000 steps to exclude startup and shutdown.

## Pilot results

| Mean ± sample SD over five seeds | Official PyTorch | USRL JAX |
|---|---:|---:|
| Final 5,000-step online return | 951.9 ± 78.6 | 970.7 ± 52.8 |
| Final 5,000-step within-run SD of episode returns | 57.8 ± 89.4 | 48.9 ± 81.7 |
| End-to-end duration (seconds) | 38.66 ± 0.38 | 22.54 ± 0.13 |
| Steady-state throughput (environment steps/s) | 835 ± 7 | 1,763 ± 10 |

USRL finished faster in all five pairs. Its final-window return was higher in two pairs, lower in two pairs and tied in one. Both implementations frequently reached the episode ceiling of 1,000. Neither implementation reported a non-finite state at the check boundaries. The single task, shortened horizon and five seeds limit conclusions about algorithmic stability.

The first seed-0 attempt stopped during agent construction because the monitoring adapter rebound the class used by the author's explicit `super()`. The adapter was corrected and that pair was rerun from the beginning. The figure and CSV use only the ten completed runs. Both native episode logs were cross-checked against the plotted episode data for each seed.

## Reproduction

Place `stream_q.py`, `optimizer.py`, `sparse_init.py` and `obs_reward_transforms.py` from the pinned upstream revision in the cluster experiment's `upstream/` directory. The paired job uses the USRL IRIDIS X environment archive and a relocatable Python 3.12 environment archived as `official-env.tgz` (top-level directory `official-env/`) with CUDA PyTorch 2.7.1, NumPy 1.26.4 and Gymnasium 1.2.3. From the USRL checkout on the cluster:

```bash
sbatch --array=0-4 --cpus-per-task=2 --mem=48G --time=00:45:00 \
  tools/iridisx.sbatch "$PWD/comparisons/cartpole_streamq/run-pair.sh"
```

Each trial records raw episode returns, 1,000-step timing milestones and run metadata under `runs/`. Run `python comparisons/cartpole_streamq/figure.py` with NumPy and Matplotlib to rebuild the PNG, PDF and per-seed CSV.
