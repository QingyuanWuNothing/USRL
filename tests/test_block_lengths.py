"""Distinct training block lengths for fresh and resumed schedules."""
import pytest

from usrl.runner import block_lengths


@pytest.mark.parametrize("total, log, checkpoint, expected", [
    (500_000, 10_000, None, [250]),          # the standard sweeps use only full blocks
    (500_000, 10_000, 500_000, [250]),
    (192, 32, 48, [32, 16]),                 # short test schedules
    (2_000, 800, 700, [250, 200, 150, 100]),
    (1_000, 1_000, 300, [250, 100, 50]),
    (100, 10_000, None, [100]),
])
def test_block_lengths(total, log, checkpoint, expected):
    assert block_lengths(total, log, checkpoint) == expected


def test_block_lengths_after_resume():
    assert block_lengths(2_000, 1_000, 700, start=1_400) == [250, 100]


def test_lengths_match_the_training_loop():
    total, log, checkpoint = 3_333, 1_000, 450
    seen, t = set(), 0
    while t < total:   # the loop in usrl.runner._train
        end = min(total, (t // log + 1) * log, (t // checkpoint + 1) * checkpoint)
        while t < end:
            length = min(250, end - t)
            seen.add(length)
            t += length
    assert block_lengths(total, log, checkpoint) == sorted(seen, reverse=True)


def test_resumed_warning_matches_blocks_after_unaligned_checkpoint(tmp_path, gpu, monkeypatch):
    from usrl import device_loop
    from usrl.runner import run

    def train(**kwargs):
        return run("stream_q_2026", "CartPole-v1", [0], total_steps=1000, log_interval=500,
                   out_dir=tmp_path, verbose=False, **kwargs)

    # The last checkpoint is at 501; all boundaries in the new schedule are multiples of 250.
    with pytest.warns(UserWarning, match="distinct training block lengths"):
        train(checkpoint_interval=501)

    calls = []
    kernels = device_loop.kernels

    def observed_kernels(*args):
        initialize, block, finite = kernels(*args)

        def observed_block(carry, start, length):
            calls.append((int(start), length))
            return block(carry, start, length)

        return initialize, observed_block, finite

    monkeypatch.setattr(device_loop, "kernels", observed_kernels)
    with pytest.warns(UserWarning, match=r"from step 501 to 1000 uses 2 distinct training block lengths "
                                         r"\(steps\): \[250, 249\]"):
        train(checkpoint_interval=500, resume=True)
    assert calls == [(501, 250), (751, 249)]
