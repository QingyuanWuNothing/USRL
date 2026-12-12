# Stream SARSA on MountainCar and Acrobot

Each task compares the authors' [pinned training loop](https://github.com/mohmdelsayed/streaming-drl/blob/9326fc3e23a401f28087ae2e41b635888740586b/stream_sarsa.py) with the USRL Stream SARSA 2026 preset on one IRIDIS X H100 80GB HBM3. The official learner runs PyTorch on CUDA with a Gymnasium environment. USRL runs its learner and float32 environment on device with 250 sequential updates per JAX scan. Seeds remain independent in the five-seed vmap. Four synchronized snapshots are saved in every mode. Each seed starts from its task-specific official weights and Gymnasium reset sequence. Exploration uses each framework's RNG.

Both sides use 30,000 transitions per seed, a 1,000-step episode cap, the same 128×128 network with layer normalization and 95% ERK sparsity, learning rate 0.0003, gamma 0.99, lambda 0.8, beta 0.99995 and the same epsilon schedule from 1 to 0.01 over 6,000 action selections. Runs use seeds 0–4. Every frozen checkpoint (10k, 20k, 25k, 30k) is evaluated with frozen observation statistics and greedy actions in the same Gymnasium 1.2.3 evaluator for 32 fixed reset seeds (10000–10031).

The online plot interpolates the trailing-3,000-step mean episode return on the common wall-clock interval of a method's five seeds. The greedy plot uses paired checkpoints and plots their mean elapsed training times. Shading is ±1 sample standard deviation across the five training seeds. Time starts before process launch and includes imports, initialization, JIT, training and logging. Queueing, unpacking software and offline evaluation are excluded. Official timings include the small initial weight export. Official and scalar USRL run once per seed; vmap has one timing observation per task. Both tasks use negative returns, with higher scores indicating better performance. The final online metric averages completed episodes over the last 5,000 transitions within each seed.

Use the pinned source and environments described in ../cartpole_sarsa/README.md. Submit from the project root with a fresh results directory for each task:

```bash
d="$PWD/comparisons/classic_sarsa"
for task in MountainCar-v0 Acrobot-v1; do
  sbatch --cpus-per-task=2 --mem=48G --time=00:35:00 --output="$d/$task-%j.log" tools/iridisx.sbatch "$d/job.sh" "$task"
done
```

Use `python comparisons/classic_sarsa/analyze.py` to regenerate both figures and the per-seed table. Use `python comparisons/classic_sarsa/verify.py` with JAX and Gymnasium for reset and one-step environmental equivalence checks.
