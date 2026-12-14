"""Per-layer rotation: logging, and norm projection (NaP) as a reference arm.

Which layers.  In ``nets.py`` every torso layer is ``y = W x + b`` followed by a
parameter-free LayerNorm over ALL entries of ``y``.  The network function is therefore
unchanged (up to the LayerNorm ``eps = 1e-5``) by

* the rescaling ``(W_l, b_l) -> c * (W_l, b_l)``, c > 0, of one WHOLE layer, bias included;
* for a dense layer, the shift ``W -> W + 1 u^T``, ``b -> b + c 1`` (the same row added to
  every unit); for a conv layer only ``b -> b + c 1``.

It is NOT unchanged by rescaling the weight without the bias (once the bias is nonzero),
nor by rescaling one unit (LayerNorm normalizes over the units jointly, not per unit).
tests/test_rotation.py checks all of these numerically.  So the scale-invariant object is
``theta_l = (W_l, b_l)`` of each torso layer of a net built with ``layer_norm: true``;
heads are never touched.

Two things are built on it, both selected by agent config keys and both off by default:

``rotation_log: true``
    Logging only (no change to training: parameters, optimizer state and actions are
    bit-identical; the agent state gains ``<e>_rot``, the reference radii ``R_l``, which
    nothing reads but the log).  Per estimator ``<e>`` and torso layer ``<l>`` the
    diagnostics gain the columns

    * ``<e>_L<l>_norm``        ``||theta_l||`` after the step;
    * ``<e>_L<l>_norm_ratio``  ``||theta_l|| / R_l`` after the step, ``R_l`` being the
      layer's reference radius (its norm at initialization unless ``sphere: project``
      with ``radius: dense``); 0 for a layer with ``R_l = 0``.  Unlike ``_norm``, whose
      first interval mean already contains the early growth, this is anchored at step 0;
    * ``<e>_L<l>_rot``         the realized rotation of the step in radians: the angle between
      ``theta_l`` before and after the whole step (operator and, if on, the projection);
    * ``<e>_L<l>_radial``      the radial share of the operator's update ``Delta = theta' - theta``:
      ``<Delta, theta>^2 / (||Delta||^2 ||theta||^2)`` in [0, 1] (0 when ``Delta = 0``).

    Like every diagnostic they are written as interval means.

``sphere: project``
    Normalize-and-Project (Lyle et al. 2024) applied to a streaming agent: after the
    operator's step each layer is rescaled back to its radius ``R_l``,
    ``theta <- R_l theta' / ||theta'||``.  ``R_l`` is the layer's norm at initialization
    (``radius: init``) or the norm of an unsparsified default init (``radius: dense``;
    the layer is rescaled once at init, which leaves the function as it is).  The
    eligibility trace is left as it is unless ``transport_trace: true``: it then keeps a
    radial component, which changes nothing in the function but is part of the next raw
    update ``delta * z`` (and of a per-weight statistic such as StreamingOptimizer's max).
    A reference arm and negative control, not a proposed method: with the layer norm
    fixed, the rotation per step is set by ``lr / R_l`` for the whole run, so the choice
    of radius is a choice of step size (see docs/unified_framework.md, section 2.8).

Removed after the first GPU screen: the ``tangent`` and ``servo`` modes (a per-layer gain
holding the rotation per step at one absolute target) and their options.  The reasons and
the numbers are in docs/unified_framework.md, section 2.8.

Sparse init.  Nothing here stores a mask, and neither does the rest of the repo: the
zeros of the sparse init are ordinary weights that the optimizer fills in.  Projection
and transport only rescale ``theta_l`` or add multiples of it, so a weight that is zero
and that the optimizer did not move stays exactly zero.

Degenerate layers.  With the sparse init a small layer can be entirely zero (e.g. the
2026 init at 95% on a 32-unit MLP zeroes both torso layers).  Such a layer has radius 0
and no direction, and LayerNorm's eps dominates there, so the projection skips it
permanently (also with ``radius: dense``) and the optimizer moves it as usual.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .. import nets

MODES = (None, "none", "project")


class RotState(NamedTuple):
    radius: tuple     # R_l per torso layer: the reference radius (0 for an all-zero layer)


def sphere_layers(netdef) -> tuple:
    """Indices into ``params["torso"]`` of the scale-invariant layers of a net."""
    return tuple(range(len(netdef.torso))) if netdef.layer_norm else ()


def dot(a, b):
    return jnp.sum(a["w"] * b["w"]) + jnp.sum(a["b"] * b["b"])


def norm(a):
    return jnp.sqrt(dot(a, a))


def axpy(c, x, y):
    """c * x + y for one layer."""
    return {k: c.astype(y[k].dtype) * x[k] + y[k] for k in ("w", "b")}


def scale(c, x):
    return {k: c.astype(x[k].dtype) * x[k] for k in ("w", "b")}


def _safe_div(a, b):
    return jnp.where(b > 0, a / jnp.where(b > 0, b, 1.0), 0.0)


def tangent(x, theta):
    """``x`` minus its component along ``theta``."""
    return axpy(-_safe_div(dot(x, theta), dot(theta, theta)), theta, x)


def project(theta, radius):
    """``theta`` rescaled to norm ``radius`` (the same function under LayerNorm)."""
    return scale(_safe_div(radius, norm(theta)), theta)


def select(pred, a, b):
    return {k: jnp.where(pred, a[k], b[k]) for k in ("w", "b")}


def rotation(before, after):
    """Angle in radians between two layer vectors.  Computed from the tangent part of the
    difference, which stays accurate for the tiny angles of one step (an arccos of the
    cosine does not in float32)."""
    d = {k: after[k] - before[k] for k in ("w", "b")}
    n = norm(before)
    along = _safe_div(dot(after, before), n)
    return jnp.arctan2(norm(tangent(d, before)), along)


def radial_share(delta, theta):
    return _safe_div(jnp.square(dot(delta, theta)), dot(delta, delta) * dot(theta, theta))


def dense_radius(layer_params) -> float:
    """Norm of a dense (unsparsified) default init of this layer: weights are
    U(-1/sqrt(fan_in), 1/sqrt(fan_in)) and biases zero, so E||theta||^2 = n_out / 3."""
    return math.sqrt(layer_params["w"].shape[0] / 3.0)


class Rotation:
    """The stage applied after an estimator's operator step (see ``Agent.apply``)."""

    def __init__(self, cfg: dict):
        mode = cfg.get("sphere")
        if mode not in MODES:
            raise ValueError(f"unknown sphere mode {mode!r}; available: project "
                             "(tangent and servo were removed, see docs/unified_framework.md section 2.8)")
        self.mode = None if mode in (None, "none") else mode
        self.log = bool(cfg.get("rotation_log", False))
        kw = dict(cfg.get("sphere_kwargs") or {})
        self.transport = bool(kw.pop("transport_trace", False))
        self.radius = kw.pop("radius", "init")
        if self.radius not in ("init", "dense"):
            raise ValueError("sphere_kwargs.radius must be 'init' or 'dense'")
        if kw:
            raise ValueError(f"unknown sphere_kwargs: {sorted(kw)}; available: transport_trace, radius")
        self.active = self.log or self.mode is not None

    # ---- state -----------------------------------------------------------------
    def init(self, netdef, params):
        """Returns (params, RotState) for one estimator.  ``params`` change only with
        ``sphere: project`` and ``radius: dense`` (each layer is rescaled, which leaves the
        function as it is).  When only logging, the radii are the norms at initialization
        whatever ``radius`` says, and ``params`` are returned as they came."""
        layers = sphere_layers(netdef)
        dt = jax.tree_util.tree_leaves(params)[0].dtype
        if not layers:
            return params, RotState(())
        torso = list(params["torso"])
        radii = []
        for l in layers:
            r = norm(torso[l])
            if self.mode is not None and self.radius == "dense":
                # an all-zero layer keeps radius 0, so ``step`` skips it for good
                live = r > 0
                r = jnp.where(live, jnp.asarray(dense_radius(torso[l]), dt), jnp.zeros((), dt))
                torso[l] = select(live, project(torso[l], r), torso[l])
            radii.append(r.astype(dt))
        if self.mode is None:
            return params, RotState(tuple(radii))
        return dict(params, torso=torso), RotState(tuple(radii))

    # ---- one step --------------------------------------------------------------
    def step(self, name: str, netdef, rs, old, new, z):
        """``old`` / ``new``: an estimator's parameters before / after its operator step;
        ``z``: its eligibility trace; ``rs``: its RotState (never modified: the radii are
        constants).  Returns (params, z, info); ``params`` and ``z`` are ``new`` and ``z``
        themselves unless ``sphere: project``."""
        layers = sphere_layers(netdef)
        info = {}
        if not layers:
            return new, z, info
        torso, ztorso = list(new["torso"]), list(z["torso"])
        for i, l in enumerate(layers):
            theta, prop = old["torso"][l], new["torso"][l]
            radius = rs.radius[i]
            out = prop
            if self.mode == "project":
                # A layer whose radius is zero (a small layer can be ALL zeros after the sparse
                # init) has no direction: the stage leaves it to the optimizer, for good.
                on = radius > 0
                out = select(on, project(prop, radius), prop)
                torso[l] = out
                if self.transport:
                    ztorso[l] = select(on, tangent(ztorso[l], out), ztorso[l])
            if self.log:
                delta = {k: prop[k] - theta[k] for k in ("w", "b")}
                n = norm(out)
                info[f"{name}_L{l}_norm"] = n.astype(jnp.float32)
                info[f"{name}_L{l}_norm_ratio"] = _safe_div(n, radius).astype(jnp.float32)
                info[f"{name}_L{l}_rot"] = rotation(theta, out).astype(jnp.float32)
                info[f"{name}_L{l}_radial"] = radial_share(delta, theta).astype(jnp.float32)
        if self.mode is None:
            return new, z, info
        return dict(new, torso=torso), dict(z, torso=ztorso), info


def forward(netdef, params, x):
    """Convenience for tests: all head outputs concatenated."""
    return jnp.concatenate([o.reshape(-1) for o in nets.net_apply(netdef, params, x)])
