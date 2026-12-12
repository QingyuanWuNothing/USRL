# Stream SARSA(λ) 2026 on CartPole-v1

This comparison changes the algorithm from Stream Q to Stream SARSA while keeping the task, hardware, seed set, budget and the scan250 protocol fixed. The reference is the [authors' Stream SARSA training script](https://github.com/mohmdelsayed/streaming-drl/blob/9326fc3e23a401f28087ae2e41b635888740586b/stream_sarsa.py). The USRL learner uses `configs/methods/stream_sarsa_2026.yaml`. Its TD target uses the sampled next action. Eligibility traces reset on episode boundaries. A time limit bootstraps from the final observation, and termination masks the bootstrap.

Every seed receives 30,000 transitions, a 1,000-step episode cap, the same initial six weight/bias arrays, 128×128 leaky ReLU MLP, layer norm, 95% ERK sparsity, learning rate 0.0003, gamma 0.99, lambda 0.8, beta 0.99995, and an epsilon schedule of 1 to 0.01 across the first 6,000 steps. Seeds 0–4 retain each framework's own exploration RNG. The official script initializes its weights normally and asserts they equal the saved arrays used by the JAX learner.

One IRIDIS X H100 80GB HBM3 allocation runs the official and scalar USRL processes in alternating order across seeds, then one five-seed vmap process. The official adapter transfers the PyTorch net and inputs to CUDA, supports Gymnasium's scalar episode statistic and records snapshots, finite-state checks and synchronized timings. USRL uses previously validated float32 CartPole on the device. Gymnasium uses float64 internal physics with float32 observations, so comparisons include differences in environment implementation as well as learning software. Scalar versus vmap controls for environment implementation. No official multi-seed batch implementation is assumed.

Fresh-process training times include imports, JIT, four snapshots, logging and process exit. Offline evaluation, archive staging and queue waiting are excluded. For comparison of total training GPU-seconds on a single H100 we sum the five serial process durations or use the duration of the one vmapped process. Each trial starts its own clock for the time–performance plot. The milestones are 1,000 steps apart. Returns average completed episodes over the preceding 3,000 steps for each seed. Lines use interpolation over the time range shared by all five seeds of a method; shading is ± 1 sample standard deviation. Time to 900 is the third of three consecutive qualifying checkpoints. Non-reaching runs remain missing and are counted separately.

At 10k, 20k, 25k and 30k we export the Q network and observation mean, moment and count for every learner. The common evaluator restores all policies, freezes the observation statistics, selects greedy actions and evaluates one episode for each of 32 held-out fixed reset seeds (10000–10031) in Gymnasium 1.2.3. The final online metric uses completed episodes in the last 5,000 training steps, with seeds weighted equally.

To reproduce on the deployed cluster, place the pinned `stream_sarsa.py` in `upstream/`. The companion optimizer, initializer and normalization modules come from the same upstream revision under `../cartpole_streamq/upstream/`. Use the previously packed JAX and PyTorch environments and the original five initialization files. From the USRL checkout:
```bash
d="$PWD/comparisons/cartpole_sarsa"
sbatch --cpus-per-task=2 --mem=48G --time=00:25:00 \
  --output="$d/job-%j.log" tools/iridisx.sbatch "$d/job.sh"
```
Use a fresh `runs/` directory. Run `python analyze.py` to regenerate the figures and per-seed summary.

## Measured results

Job 2579810 completed on swarmh1001. Across seeds 0–4, five serial official processes took 197.37 seconds in total, five serial USRL processes 32.93 seconds, and a single five-seed USRL process 16.86 seconds. The individual-process means were 39.47 and 6.59 seconds for official and scalar USRL. The online return over the final 5,000 steps was 851.8 ± 141.4 for official and 916.4 ± 153.3 for USRL. Final held-out greedy returns were 852.0 ± 243.5 and 876.5 ± 263.9 (mean ± sample SD over five training seeds). Both modes of USRL produced identical per-episode online logs across all five paired runs. Four seeds per implementation confirmed the online 900 threshold. Each timing reflects one experimental run per seed or group.
