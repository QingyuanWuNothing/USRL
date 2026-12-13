"""Small pure-JAX networks used by streaming agents.

Weights use PyTorch layouts (dense: ``(out, in)``, conv: ``(O, I, kh, kw)``)
so that initialization schemes -- in particular the row-wise sparse
initializations of stream-x -- have exactly the same meaning as in the
official PyTorch code.  Networks act on a *single* (unbatched) input; the
runner vmaps over seeds.

Architectures (matching the official stream-x code):

* ``mlp``          Dense -> LN -> act, repeated per hidden size, then heads.
* ``minatar_cnn``  Conv(C->16, 3x3, s1) -> LN -> act -> flatten -> Dense(h)
                   -> LN -> act -> heads.  Input (10, 10, C) is moved to CHW.
* ``atari_cnn``    Conv(4->32, 8, s5) / Conv(32->64, 4, s3) / Conv(64->64, 3, s2),
                   each followed by LN over (C, H, W) and act, then
                   Dense(h) -> LN -> act -> heads.  Input (4, 84, 84).

LN is parameter-free layer normalization over *all* dimensions of the
per-sample activation (PyTorch ``LayerNorm(shape, elementwise_affine=False)``,
eps=1e-5).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np

# --------------------------------------------------------------------------
# Layer descriptions
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Dense:
    n_in: int
    n_out: int


@dataclass(frozen=True)
class Conv:
    c_in: int
    c_out: int
    kernel: int
    stride: int


@dataclass(frozen=True)
class NetDef:
    """A torso (sequence of layers, each followed by LN + activation) and heads."""

    input_kind: str  # "flat" | "hwc" | "chw"
    torso: tuple
    heads: tuple  # tuple of Dense
    layer_norm: bool = True
    activation: str = "leaky_relu"
    extra: dict = field(default_factory=dict, compare=False, hash=False)


def _conv_out(size: int, k: int, s: int) -> int:
    return (size - k) // s + 1


def make_netdef(
    arch: str,
    obs_shape: Sequence[int],
    head_dims: Sequence[int],
    hidden: Sequence[int] | int = (128, 128),
    layer_norm: bool = True,
    activation: str = "leaky_relu",
) -> NetDef:
    obs_shape = tuple(int(d) for d in obs_shape)
    if isinstance(hidden, int):
        hidden = (hidden,)
    hidden = tuple(int(h) for h in hidden)
    heads_in = None
    torso: list = []
    if arch == "mlp":
        n_in = int(np.prod(obs_shape))
        for h in hidden:
            torso.append(Dense(n_in, h))
            n_in = h
        heads_in = n_in
        kind = "flat"
    elif arch == "minatar_cnn":
        h_, w_, c = obs_shape
        torso.append(Conv(c, 16, 3, 1))
        flat = 16 * _conv_out(h_, 3, 1) * _conv_out(w_, 3, 1)
        n_in = flat
        for h in hidden:
            torso.append(Dense(n_in, h))
            n_in = h
        heads_in = n_in
        kind = "hwc"
    elif arch == "atari_cnn":
        c, h_, w_ = obs_shape
        specs = [(c, 32, 8, 5), (32, 64, 4, 3), (64, 64, 3, 2)]
        for ci, co, k, s in specs:
            torso.append(Conv(ci, co, k, s))
            h_, w_ = _conv_out(h_, k, s), _conv_out(w_, k, s)
        n_in = 64 * h_ * w_
        for h in hidden:
            torso.append(Dense(n_in, h))
            n_in = h
        heads_in = n_in
        kind = "chw"
    else:
        raise ValueError(f"unknown architecture {arch!r}")
    heads = tuple(Dense(heads_in, int(d)) for d in head_dims)
    return NetDef(kind, tuple(torso), heads, layer_norm, activation)


# --------------------------------------------------------------------------
# Initialization
# --------------------------------------------------------------------------


def _fan_in(layer) -> int:
    if isinstance(layer, Dense):
        return layer.n_in
    return layer.c_in * layer.kernel * layer.kernel


def _wshape(layer):
    if isinstance(layer, Dense):
        return (layer.n_out, layer.n_in)
    return (layer.c_out, layer.c_in, layer.kernel, layer.kernel)


def init_net(key: jax.Array, netdef: NetDef, bias_init: str = "zeros", dtype=jnp.float32):
    """Dense init: weights U(-1/sqrt(fan_in), 1/sqrt(fan_in)) (PyTorch default bound).

    ``bias_init="zeros"`` matches stream-x; ``"torch"`` draws biases from the
    same uniform as PyTorch's default ``nn.Linear`` / ``nn.Conv2d`` init.
    """
    layers = list(netdef.torso) + list(netdef.heads)
    keys = jax.random.split(key, 2 * len(layers))
    params = []
    for i, layer in enumerate(layers):
        bound = math.sqrt(1.0 / _fan_in(layer))
        w = jax.random.uniform(keys[2 * i], _wshape(layer), dtype, -bound, bound)
        n_out = _wshape(layer)[0]
        if bias_init == "zeros":
            b = jnp.zeros((n_out,), dtype)
        elif bias_init == "torch":
            b = jax.random.uniform(keys[2 * i + 1], (n_out,), dtype, -bound, bound)
        else:
            raise ValueError(bias_init)
        params.append({"w": w, "b": b})
    n_torso = len(netdef.torso)
    return {"torso": params[:n_torso], "heads": params[n_torso:]}


def init_net_orthogonal(key: jax.Array, netdef: NetDef, hidden_gain: float = math.sqrt(2.0), head_gains=(1.0,), dtype=jnp.float32):
    """CleanRL ``layer_init``: orthogonal weights with gain ``hidden_gain`` for the
    torso and ``head_gains[i]`` for head i; zero biases."""
    layers = list(netdef.torso) + list(netdef.heads)
    n_torso = len(netdef.torso)
    keys = jax.random.split(key, len(layers))
    params = []
    for i, layer in enumerate(layers):
        gain = hidden_gain if i < n_torso else head_gains[min(i - n_torso, len(head_gains) - 1)]
        shape = _wshape(layer)
        w = jax.nn.initializers.orthogonal(gain)(keys[i], (shape[0], int(np.prod(shape[1:]))), dtype).reshape(shape)
        params.append({"w": w, "b": jnp.zeros((shape[0],), dtype)})
    return {"torso": params[:n_torso], "heads": params[n_torso:]}


def _row_mask(key, n_rows: int, row_width: int, num_zeros: int):
    """Boolean keep-mask: each row has exactly ``num_zeros`` randomly chosen zeros."""
    if num_zeros <= 0:
        return jnp.ones((n_rows, row_width), bool)
    u = jax.random.uniform(key, (n_rows, row_width))
    ranks = jnp.argsort(jnp.argsort(u, axis=1), axis=1)
    return ranks >= num_zeros


def _sparsify_weight(key, w, sparsity: float):
    rows = w.reshape(w.shape[0], -1)
    num_zeros = int(math.ceil(sparsity * rows.shape[1]))
    mask = _row_mask(key, rows.shape[0], rows.shape[1], num_zeros)
    return (rows * mask).reshape(w.shape)


def _all_weights(nets):
    """Yield (net_index, group, layer_index) for every weight in a list of nets."""
    for ni, p in enumerate(nets):
        for group in ("torso", "heads"):
            for li in range(len(p[group])):
                yield ni, group, li


def sparse_init_per_layer(key, nets: list, sparsity: float = 0.9) -> list:
    """stream-x 2024 SparseInit: every Linear/Conv weight row keeps a fraction
    (1 - sparsity) of its fan-in, i.e. ``ceil(sparsity * fan_in)`` zeros per row."""
    nets = jax.tree_util.tree_map(lambda x: x, nets)
    idx = list(_all_weights(nets))
    keys = jax.random.split(key, max(len(idx), 1))
    for k, (ni, g, li) in zip(keys, idx):
        nets[ni][g][li]["w"] = _sparsify_weight(k, nets[ni][g][li]["w"], sparsity)
    return nets


def erk_layer_sparsities(shapes: list, target_sparsity: float, min_density: float = 0.0, max_density: float = 1.0):
    """Layer sparsities of the stream-x 2026 global (ERK-style) sparse init.

    Mirrors ``sparse_init.py`` on the official 2026 branch, including its fan
    definition for conv layers (fan_in = C_in, fan_out = C_out + kh + kw).
    """
    infos = []
    for shape in shapes:
        if len(shape) == 2:
            fan_out, fan_in = shape
            infos.append((fan_in, fan_out, fan_out * fan_in))
        else:
            co, ci, kh, kw = shape
            infos.append((ci, co + kh + kw, co * ci * kh * kw))
    target_nonzeros = (1 - target_sparsity) * sum(n for _, _, n in infos)
    dense: set = set()
    remaining = set(range(len(infos)))
    eps = 0.0
    while remaining:
        nonzeros_dense = sum(infos[i][2] for i in dense)
        sum_fans = sum(infos[i][0] + infos[i][1] for i in remaining)
        eps = (target_nonzeros - nonzeros_dense) / max(sum_fans, 1e-12)
        new_dense = [i for i in remaining if eps * (infos[i][0] + infos[i][1]) / infos[i][2] >= 1.0]
        if not new_dense:
            break
        dense.update(new_dense)
        remaining.difference_update(new_dense)
    out = []
    for i, (fi, fo, n) in enumerate(infos):
        density = 1.0 if i in dense else eps * (fi + fo) / n
        density = max(min_density, min(density, max_density, 1.0))
        out.append(1 - density)
    return out


def sparse_init_global(key, nets: list, target_sparsity: float = 0.95) -> list:
    """stream-x 2026 layer-aware sparse init applied jointly over all ``nets``
    (the official code calls it once on all modules of an agent, so actor and
    critic share one sparsity budget)."""
    nets = jax.tree_util.tree_map(lambda x: x, nets)
    idx = list(_all_weights(nets))
    shapes = [nets[ni][g][li]["w"].shape for ni, g, li in idx]
    sparsities = erk_layer_sparsities(shapes, target_sparsity)
    keys = jax.random.split(key, max(len(idx), 1))
    for k, (ni, g, li), s in zip(keys, idx, sparsities):
        nets[ni][g][li]["w"] = _sparsify_weight(k, nets[ni][g][li]["w"], s)
    return nets


def apply_init_scheme(key, nets: list, scheme: str, sparsity: float) -> list:
    if scheme in (None, "dense", "none"):
        return nets
    if scheme == "sparse_2024":
        return sparse_init_per_layer(key, nets, sparsity)
    if scheme == "sparse_2026":
        return sparse_init_global(key, nets, sparsity)
    raise ValueError(f"unknown init scheme {scheme!r}")


# --------------------------------------------------------------------------
# Forward pass
# --------------------------------------------------------------------------


def layer_norm(x, eps: float = 1e-5):
    mean = jnp.mean(x)
    var = jnp.mean(jnp.square(x - mean))
    return (x - mean) / jnp.sqrt(var + eps)


def _act(name: str, x):
    if name == "leaky_relu":
        return jax.nn.leaky_relu(x, 0.01)
    if name == "relu":
        return jax.nn.relu(x)
    if name == "tanh":
        return jnp.tanh(x)
    if name == "identity":
        return x
    raise ValueError(name)


def _conv(x, w, b, stride):
    y = jax.lax.conv_general_dilated(
        x[None], w, (stride, stride), "VALID", dimension_numbers=("NCHW", "OIHW", "NCHW")
    )[0]
    return y + b[:, None, None]


def torso_apply(netdef: NetDef, params, x):
    x = jnp.asarray(x).astype((params["torso"] or params["heads"])[0]["w"].dtype)
    if netdef.input_kind == "flat":
        x = x.reshape(-1)
    elif netdef.input_kind == "hwc":
        x = jnp.moveaxis(x, -1, 0)
    for layer, p in zip(netdef.torso, params["torso"]):
        if isinstance(layer, Conv):
            x = _conv(x, p["w"], p["b"], layer.stride)
        else:
            x = x.reshape(-1) @ p["w"].T + p["b"]
        if netdef.layer_norm:
            x = layer_norm(x)
        x = _act(netdef.activation, x)
    return x.reshape(-1)


def net_apply(netdef: NetDef, params, x):
    """Returns a tuple with one output per head."""
    h = torso_apply(netdef, params, x)
    return tuple(h @ p["w"].T + p["b"] for p in params["heads"])
