"""Slurm array scripts."""
import subprocess

from usrl.slurm import expand, together, write_slurm

SWEEP = {"name": "s", "methods": ["stream_q_2026"], "envs": ["CartPole-v1"], "seeds": "0-4", "seeds_per_job": 1}


def test_one_job_per_gpu_by_default(tmp_path):
    script = write_slurm(SWEEP, expand(SWEEP), tmp_path).read_text()
    lines = (tmp_path / "jobs.txt").read_text().splitlines()
    assert len(lines) == 5 and "--array=0-4%" in script
    assert all(line.startswith("python -m usrl.runner") for line in lines)
    assert "XLA_PYTHON_CLIENT_PREALLOCATE" not in script


def test_jobs_share_a_gpu(tmp_path):
    sweep = dict(SWEEP, slurm={"jobs_per_gpu": 2, "cpus_per_task": 1})
    script = write_slurm(sweep, expand(sweep), tmp_path).read_text()
    lines = (tmp_path / "jobs.txt").read_text().splitlines()
    assert "--array=0-2%" in script and "--cpus-per-task=2" in script
    assert "export XLA_PYTHON_CLIENT_PREALLOCATE=false" in script
    assert [line.count("usrl.runner") for line in lines] == [2, 2, 1]
    assert sum(line.count(f"--seeds {seed} ") for line in lines for seed in range(5)) == 5


def test_together_waits_for_all_and_reports_failure(tmp_path):
    ok = together([f"sleep 0.2; touch {tmp_path}/a", f"touch {tmp_path}/b"])
    assert subprocess.run(["bash", "-c", ok]).returncode == 0
    assert (tmp_path / "a").exists() and (tmp_path / "b").exists()
    bad = together(["false", f"sleep 0.2; touch {tmp_path}/c"])
    assert subprocess.run(["bash", "-c", bad]).returncode == 1
    assert (tmp_path / "c").exists()   # the other process still ran to completion
    assert together(["x"]) == "x"
