"""Summary of the GPU packing probe."""
import pandas as pd

from comparisons.gpu_packing.probe import FIELDS
from comparisons.gpu_packing.summarize import summarize


def test_summarize_totals_layouts_and_flags_incomplete_groups(tmp_path):
    def row(layout, seeds, processes, process, rate, late=0):
        return dict(zip(FIELDS, [layout, "JAX/CartPole-v1", "stream_q_2026", seeds, processes, process, "H100", 5.0,
                                 late, 1000, 1.0, rate, rate * seeds, 1e6 / rate, 100.0]))
    rows = [row("alone", 1, 1, 0, 10_000), row("wide", 4, 1, 0, 8_000),
            row("shared", 1, 2, 0, 9_000), row("shared", 1, 2, 1, 7_000),
            row("shared", 1, 4, 0, 6_000), row("shared", 1, 4, 1, 6_000, late=1)]   # 2 of 4 reported, 1 late
    path = tmp_path / "rows.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    table = summarize([path]).set_index(["layout", "seeds"])
    assert table.loc[("wide", 4), "speedup_vs_alone"] == 3.2
    assert table.loc[("shared", 2), "seed_steps_per_s"] == 16_000
    assert table.loc[("shared", 2), "slowest_process_steps_per_s"] == 7_000
    assert table.loc[("shared", 2), "valid"] and not table.loc[("shared", 4), "valid"]


def test_runs_and_baselines_stay_separate_and_memory_is_nullable(tmp_path):
    def row(run, layout="alone", worker=0, n=1, rate=10, memory=1.5, code=0):
        return dict(run_id=run, task="Pong", method="Q", layout=layout, process=worker, processes=n,
                    seeds_in_process=1, steps_per_s=rate, seed_steps_per_s=rate,
                    compile_s=1, peak_gpu_mb=memory, exit_code=code, late_start=0)

    data = [row("a"), row("b", rate=20), row("a", "shared", 0, 2), row("b", "shared", 0, 2),
            row("a", "shared", 1, 2, memory=None), row("b", "shared", 1, 2),
            row("dup"), row("dup"), row("dup", "shared", 0, 2), row("dup", "shared", 0, 2),
            row("wrong", "shared", 2, 2), row("wrong", "shared", 0, 2),
            row("missing", "shared", 1, 2), row("oom", memory=None, code=1),
            row("oom", "shared", 0, 2), row("oom", "shared", 1, 2)]
    path = tmp_path / "runs.csv"
    pd.DataFrame(data).to_csv(path, index=False)
    table = summarize([path]).set_index(["run_id", "layout"])
    assert table.loc[("a", "shared"), "speedup_vs_alone"] == 2
    assert pd.isna(table.loc[("a", "shared"), "peak_gpu_mb"])
    assert table.loc[("b", "shared"), "speedup_vs_alone"] == 1
    assert table.loc[("b", "shared"), "peak_gpu_mb"] == 3
    for key in [("dup", "alone"), ("dup", "shared"), ("wrong", "shared"), ("missing", "shared"), ("oom", "alone")]:
        assert not table.loc[key, "valid"]
        assert pd.isna(table.loc[key, "seed_steps_per_s"])
    assert table.loc[("oom", "shared"), "valid"]
    assert pd.isna(table.loc[("oom", "shared"), "speedup_vs_alone"])


def test_layouts_finish_other_workers_and_widths_after_failure(tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path

    directory = Path(__file__).resolve().parents[1] / "comparisons/gpu_packing"
    fake = tmp_path / "comparisons/gpu_packing/probe.py"
    fake.parent.mkdir(parents=True)
    fake.write_text(f"""
import sys
sys.path.insert(0, {str(directory)!r})
import probe
def measure(args):
    if (args.layout == 'wide' and args.seeds == 2 or
            args.layout == 'shared' and args.processes == 2 and args.process == 0):
        sys.exit(42)
    return dict(steps_per_s=10, seed_steps_per_s=10 * args.seeds, compile_s=1, late_start=0)
probe.measure = measure
probe.main()
""")
    out = tmp_path / "shared output.csv"
    env = dict(os.environ, PATH=str(Path(sys.executable).parent) + ":" + os.environ["PATH"],
               WIDTHS="2 3", COMPILE_ALLOWANCE="0")
    for _ in range(2):
        run = subprocess.run(["bash", str(directory / "layouts.sh"), "task", "method", str(out)],
                             cwd=tmp_path, env=env)
        assert run.returncode == 1
    raw = pd.read_csv(out)
    assert raw.run_id.nunique() == 2
    assert list(raw.exit_code.value_counts().sort_index()) == [12, 4]
    for _, group in summarize([out]).groupby("run_id"):
        table = group.set_index(["layout", "seeds"])
        assert not table.loc[("wide", 2), "valid"]
        assert table.loc[("shared", 2), "reported"] == 1
        assert not table.loc[("shared", 2), "valid"]
        assert table.loc[("wide", 3), "valid"] and table.loc[("shared", 3), "valid"]
        assert table.peak_gpu_mb.isna().all()
