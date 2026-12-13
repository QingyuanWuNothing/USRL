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
