# How many learners fit on one GPU, and in which layout

One small-network learner leaves most of an H100 idle: the CartPole logs in this directory's
siblings show about the same step time for one seed and for five. The Atari sweeps still use
one seed per GPU, a setting inherited from the CPU runner. This probe measures what to use
instead. No GPU results are recorded here yet.

## Layouts

| Layout | What runs | Effect on results |
| --- | --- | --- |
| `alone` | one process, one seed | the reference |
| `wide` | one process, N seeds batched in one program (`seeds_per_job: N`) | batch shape changes, so GPU trajectories can differ from single-seed runs |
| `shared` | N processes, one seed each, on the same GPU (`slurm: {jobs_per_gpu: N}`) | each process runs the same program as `alone` |

`probe.py` builds the same training kernels as `usrl-run`, compiles them, then counts the
250-step blocks completed in a fixed window (30 s), synchronizing after every block. For
`shared`, all N processes compile first and start their windows at the same wall-clock time;
a process that is still compiling at that time is flagged `late_start` and its group is
marked invalid in the summary. Logging and checkpointing are not included.

## Running

```sh
sbatch comparisons/gpu_packing/probe.sh        # five tasks, N = 4, 16, 64
python comparisons/gpu_packing/summarize.py results/gpu-packing/ARRAY_JOB_ID
```

The array covers CartPole, MinAtar Breakout, Brax hopper, JAXtari Pong and EnvPool Pong.
It asks for 64 CPU cores so that 64 shared processes each have one; lower `-c` and set
`WIDTHS="4 16"` if the partition does not offer that. `COMPILE_ALLOWANCE` (240 s) is the
time given to a shared group to compile before its window opens. To try the scripts
without a GPU: `bash comparisons/gpu_packing/layouts.sh JAX/CartPole-v1 stream_q_2026 out.csv cpu`.

## Reading the summary

- `seed_steps_per_s`: total over the layout. `speedup_vs_alone` is the gain in GPU-hours.
- `slowest_process_steps_per_s`: for `shared`, how much each run slows down; this sets the
  wall time of a job.
- `peak_gpu_mb`: bounds N by memory (summed over processes for `shared`).
- Choose `shared` when its speedup is close to that of `wide`: it costs nothing in
  reproducibility. Choose `wide` only where it is clearly faster, and then fix the width
  for the whole experiment.

Not covered: CUDA MPS. If the cluster offers it, rerun the `shared` rows under MPS; without
it the processes take turns on the GPU.
