# Cold-start scan length, seed batching and held-out policy evaluation

One GPU allocation (one H100 80GB HBM3, 2 CPU cores, 48 GiB host memory) runs all new comparisons. Training uses Stream Q(λ) 2026, the five previously saved initial weight sets, 30,000 transitions per seed and the existing 1,000-step CartPole episode cap. GPU compilation caching is disabled between fresh interpreters. The device training arms call the same online transition function. Each transition updates its own learner before the following transition.

1. Run scan250 and scan256 once per seed, alternating order across seeds. Each 1,000-step interval uses four calls. Scan250 uses four blocks of 250; scan256 uses three of 256 and one of 232. Select the smaller mean full-process duration before measuring seed batching.
2. Compare the selected width in a fresh five-seed vmapped process and in five fresh single-seed processes, all sequentially on the same allocated GPU. Count 150,000 transitions per treatment. Each vector lane has its own environment, reset sequence, RNG, weights, traces, normalization and counters. The group timer includes launches, JIT, training, logging, checkpoints and exits. Timed training GPU-seconds equal group seconds on this single GPU; queue, unpacking, offline evaluation and unrelated work in the allocation are excluded. This is one group timing per treatment, with vmap run before serial.
3. Save weights and observation moments at 10k, 20k, 25k and 30k in each arm, and replay the original USRL Gymnasium training on the same seeds with the same checkpoint hook. Evaluate frozen greedy policies in Gymnasium 1.2.3 on held-out resets 10000–10031 (one episode each). Use the training observation mean and sample variance unchanged. Identical saved policies share deterministic evaluation results. Evaluation time is excluded from all training curves.

The official PyTorch curve uses the previous real run (same GPU model and seeds, different allocation, original logging with no added snapshot writes). The online plot aligns measured 1,000-step milestones in elapsed seconds within each method's common five-seed interval. Returns are per-seed trailing 3,000-step completed-episode means; the band is ±1 sample SD across training seeds. Time to 900 is the third of three consecutive qualifying checkpoints. Single-seed latencies start at their own process launch, and all vector lanes start together. Missing thresholds are retained. Steady throughput excludes initialization and shutdown using steps 5k to 29k.

The file `per_seed.csv` holds the timings, thresholds and final 5k episode means. `evaluation.csv` contains individual held-out episode returns. Each run directory retains its own episode, diagnostic and snapshot files. To reproduce in a fresh results directory, run `bash comparisons/cartpole_streamq/device/batching/job.sh` from the repository root. `analyze.py` regenerates both figures from the collected results.

## Results

Scan250 won all five paired trials. Mean first-1k time fell from 6.24 to 4.22 seconds and mean end-to-end time from 8.79 to 6.75 seconds. Steady-state rates were 13,203 and 13,219 steps/s for scan256 and scan250, respectively. Per-seed episodes and diagnostics matched byte for byte between widths.

With scan250, the fresh serial group took 33.61 s and the vmapped group 17.28 s (1.95×). Median confirmed time to 900, from each learner's process launch, was 5.10 s in the serial control and 15.39 s in vmap. All five learners met the target. Serial and vmap episodes matched exactly. Diagnostics had floating-point differences. The independent Gymnasium replay also reproduced all five historical Gymnasium episode logs.

For device-trained seed 4, mean held-out greedy returns at 10k/20k/25k/30k were 1000/1000/968.91/290.47. Gymnasium-trained seed 4 scored 227.22/966.41/1000/934.59 on the same episodes. Every device variant had identical held-out episode returns at the measured checkpoints. This establishes degradation of the final device-trained policy on the reference environment; its underlying cause is untested.

All curves represent Stream Q(λ). PureJaxQL informed the execution and evaluation design.
