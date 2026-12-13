"""How many times a run's schedule compiles the training program."""
import pytest

from usrl.runner import block_lengths


@pytest.mark.parametrize("total, log, checkpoint, expected", [
    (500_000, 10_000, None, [250]),          # the standard sweeps: one compilation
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
