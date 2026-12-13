"""Online signal normalization used by streaming agents.

All functions are pure and operate on a single seed; the runner vmaps them.

The Welford statistics match the official stream-x ``SampleMeanStd``:
variance is reported as 1 until two samples have been seen, and uses the
unbiased (n - 1) estimator afterwards.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp


class MeanStd(NamedTuple):
    mean: jax.Array
    p: jax.Array  # running sum of squared deviations
    count: jax.Array  # scalar


def meanstd_init(shape, dtype=jnp.float32) -> MeanStd:
    return MeanStd(jnp.zeros(shape, dtype), jnp.zeros(shape, dtype), jnp.zeros((), dtype))


def meanstd_update(stats: MeanStd, x: jax.Array) -> MeanStd:
    x = x.astype(stats.mean.dtype)
    count = stats.count + 1
    mean = stats.mean + (x - stats.mean) / count
    p = stats.p + (x - stats.mean) * (x - mean)
    return MeanStd(mean, p, count)


def meanstd_var(stats: MeanStd) -> jax.Array:
    return jnp.where(stats.count < 2, jnp.ones_like(stats.p), stats.p / jnp.maximum(stats.count - 1, 1))


# --------------------------------------------------------------------------
# Observation normalization
# --------------------------------------------------------------------------


def obs_norm_init(obs_shape, shared_axis: int | None = None, dtype=jnp.float32) -> MeanStd:
    if shared_axis is None:
        shape = tuple(obs_shape)
    else:
        shape = tuple(d for i, d in enumerate(obs_shape) if i != shared_axis)
    return meanstd_init(shape, dtype)


def obs_norm_step(stats: MeanStd, obs: jax.Array, shared_axis: int | None = None, eps: float = 1e-8):
    """Update statistics with ``obs`` and return (stats, normalized obs).

    With ``shared_axis`` (frame-stacked Atari) each frame along that axis is
    folded into the statistics in order, then every frame is normalized with
    the final statistics -- exactly as the official 2026 implementation does.
    """
    obs = obs.astype(stats.mean.dtype)
    if shared_axis is None:
        stats = meanstd_update(stats, obs)
        return stats, (obs - stats.mean) / jnp.sqrt(meanstd_var(stats) + eps)
    frames = jnp.moveaxis(obs, shared_axis, 0)
    for frame in frames:   # a static, short stack: unrolled, so no nested loop inside the training scan
        stats = meanstd_update(stats, frame)
    mean = jnp.expand_dims(stats.mean, shared_axis)
    var = jnp.expand_dims(meanstd_var(stats), shared_axis)
    return stats, (obs - mean) / jnp.sqrt(var + eps)


# --------------------------------------------------------------------------
# Reward scaling by the running std of a discounted return trace
# --------------------------------------------------------------------------


class RewardScaleState(NamedTuple):
    stats: MeanStd
    trace: jax.Array


def reward_scale_init(dtype=jnp.float32) -> RewardScaleState:
    return RewardScaleState(meanstd_init((), dtype), jnp.zeros((), dtype))


def reward_scale_step(
    state: RewardScaleState,
    reward: jax.Array,
    done: jax.Array,
    gamma: float,
    variant: str = "2026",
    eps: float = 1e-8,
):
    """Scale ``reward`` by the std of a discounted reward trace.

    variant "2026": trace <- gamma * trace + r; update stats; scale; reset trace
                    after the episode ends (official obs_reward_transforms.py).
    variant "2024": trace <- gamma * trace * (1 - done) + r, i.e. the trace is
                    cleared *before* adding a terminal reward (official
                    normalization_wrappers.py ScaleReward).
    """
    reward = jnp.asarray(reward, state.trace.dtype)
    done = jnp.asarray(done, state.trace.dtype)
    if variant == "2024":
        trace = state.trace * gamma * (1.0 - done) + reward
        stats = meanstd_update(state.stats, trace)
        scaled = reward / jnp.sqrt(meanstd_var(stats) + eps)
        return RewardScaleState(stats, trace), scaled
    if variant == "2026":
        trace = state.trace * gamma + reward
        stats = meanstd_update(state.stats, trace)
        scaled = reward / jnp.sqrt(meanstd_var(stats) + eps)
        trace = trace * (1.0 - done)
        return RewardScaleState(stats, trace), scaled
    raise ValueError(f"unknown reward-scaling variant {variant!r}")


# --------------------------------------------------------------------------
# Gymnasium-style running statistics (used by the PPO1 baseline)
# --------------------------------------------------------------------------


class RunningMeanStd(NamedTuple):
    """``gymnasium.wrappers.utils.RunningMeanStd``: mean 0, var 1, count 1e-4 at start,
    parallel-variance update with one sample at a time."""

    mean: jax.Array
    var: jax.Array
    count: jax.Array


def rms_init(shape, dtype=jnp.float32) -> RunningMeanStd:
    return RunningMeanStd(jnp.zeros(shape, dtype), jnp.ones(shape, dtype), jnp.asarray(1e-4, dtype))


def rms_update(rms: RunningMeanStd, x: jax.Array) -> RunningMeanStd:
    x = x.astype(rms.mean.dtype)
    delta = x - rms.mean
    tot = rms.count + 1.0
    mean = rms.mean + delta / tot
    m2 = rms.var * rms.count + jnp.square(delta) * rms.count / tot
    return RunningMeanStd(mean, m2 / tot, tot)


def gym_obs_norm_step(rms: RunningMeanStd, obs: jax.Array, eps: float = 1e-8):
    """``NormalizeObservation``: update, then normalize."""
    rms = rms_update(rms, obs)
    return rms, (obs.astype(rms.mean.dtype) - rms.mean) / jnp.sqrt(rms.var + eps)


class GymRewardState(NamedTuple):
    rms: RunningMeanStd
    ret: jax.Array


def gym_reward_init(dtype=jnp.float32) -> GymRewardState:
    return GymRewardState(rms_init((), dtype), jnp.zeros((), dtype))


def gym_reward_step(state: GymRewardState, reward, terminated, gamma: float, eps: float = 1e-8):
    """``NormalizeReward``: the discounted return is cleared only on *termination*
    (not truncation), updated, and the reward divided by its running std."""
    reward = jnp.asarray(reward, state.ret.dtype)
    ret = state.ret * gamma * (1.0 - jnp.asarray(terminated, state.ret.dtype)) + reward
    rms = rms_update(state.rms, ret)
    return GymRewardState(rms, ret), reward / jnp.sqrt(rms.var + eps)
