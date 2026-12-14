"""Per-layer rotation: logging, norm projection (NaP) and the rotation servo.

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

Three things are built on it, all selected by agent config keys and all off by default:

``rotation_log: true``
    Logging only (no change to training).  Per estimator ``<e>`` and torso layer ``<l>``
    the diagnostics gain the columns

    * ``<e>_L<l>_norm``    ``||theta_l||`` after the step;
    * ``<e>_L<l>_rot``     the realized rotation of the step in radians: the angle between
      ``theta_l`` before and after the whole step (operator and, if on, the sphere stage);
    * ``<e>_L<l>_radial``  the radial share of the operator's update ``Delta = theta' - theta``:
      ``<Delta, theta>^2 / (||Delta||^2 ||theta||^2)`` in [0, 1] (0 when ``Delta = 0``).

    Like every diagnostic they are written as interval means.

``sphere: project``
    Normalize-and-Project (Lyle et al. 2024) applied to a streaming agent: after the
    operator's step each layer is rescaled back to its radius ``R_l``,
    ``theta <- R_l theta' / ||theta'||``.  The eligibility trace is left as it is unless
    ``transport_trace: true``: it then keeps a radial component, which changes nothing in
    the function but is part of the next raw update ``delta * z`` (and of a per-weight
    statistic such as StreamingOptimizer's max).

``sphere: tangent`` / ``sphere: servo``
    The operator's update is made tangent, ``Delta_t = Delta - <Delta, theta>/||theta||^2 theta``,
    scaled by a gain ``s`` and retracted, ``theta <- R_l (theta + s Delta_t)/||theta + s Delta_t||``;
    the step rotates the layer by exactly ``arctan(s ||Delta_t|| / R_l)``.  ``tangent`` uses
    ``s = 1``.  ``servo`` sets ``s`` to hold the RMS rotation per step at ``omega_t``::

        rot   = ||Delta_t|| / R_l                               rotation per unit gain
        rbar  = sqrt(v / (1 - b_r^(t-1)))                       from PREVIOUS steps only
        s     = clip(omega_t / rbar, s_min, s_max)              (s = 1 on the first step)
        s     = min(s, omega_max_ratio * omega_t / rot)         hard cap on this step (may go below s_min)
        v    <- b_r v + (1 - b_r) rot^2
        omega_t = omega * max(f_min, (1 + t/T0)^(-schedule_p))

    ``s`` is relative to the configured optimizer's own step (``s = 1`` is that step), so
    ``s_max`` bounds how far the servo can amplify a small update.  The gain is
    predictable; the cap is not (it depends on this step's update), so its bind rate is
    logged.  With ``transport_trace`` (default for these two arms) the trace is made
    tangent at the new point, ``z <- z - <z, theta>/||theta||^2 theta``.

    Extra diagnostics: ``<e>_L<l>_gain`` (``s``) and ``<e>_L<l>_cap`` (1 when the cap bound).

Sparse init.  Nothing here stores a mask, and neither does the rest of the repo: the
zeros of the sparse init are ordinary weights that the optimizer fills in.  Projection,
tangent projection and transport only add multiples of ``theta_l`` (or rescale it), so a
weight that is zero and that the optimizer did not move stays exactly zero.  The
``center`` ablation is the one exception (it subtracts a mean from the update).

Degenerate layers.  With the sparse init a small layer can be entirely zero (e.g. the
2026 init at 95% on a 32-unit MLP zeroes both torso layers).  Such a layer has radius 0
and no direction, and LayerNorm's eps dominates there, so the sphere stage skips it
permanently; its ``_gain`` is logged as 1 and the optimizer moves it as usual.

The servo is new and unvalidated; see docs/unified_framework.md, section 2.8.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .. import nets

MODES = (None, "none", "project", "tangent", "servo")


class RotState(NamedTuple):
    radius: tuple     # R_l per torso layer
    v: tuple          # EMA of rot^2 per torso layer (servo)
    t: jax.Array      # number of steps taken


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


def retract(theta, step, radius):
    return project(axpy(jnp.ones((), theta["w"].dtype), step, theta), radius)


def select(pred, a, b):
    return {k: jnp.where(pred, a[k], b[k]) for k in ("w", "b")}


def center(x):
    """Remove the shift-gauge part of a layer vector: the unit-mean row of a dense weight
    and the mean of the bias; for a conv layer only the mean of the bias."""
    w = x["w"] - jnp.mean(x["w"], axis=0, keepdims=True) if x["w"].ndim == 2 else x["w"]
    return {"w": w, "b": x["b"] - jnp.mean(x["b"])}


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
            raise ValueError(f"unknown sphere mode {mode!r}; available: project, tangent, servo")
        self.mode = None if mode in (None, "none") else mode
        self.log = bool(cfg.get("rotation_log", False))
        kw = dict(cfg.get("sphere_kwargs") or {})
        self.transport = bool(kw.pop("transport_trace", self.mode in ("tangent", "servo")))
        self.center = bool(kw.pop("center", False))
        self.radius = kw.pop("radius", "init")
        if self.radius not in ("init", "dense"):
            raise ValueError("sphere_kwargs.radius must be 'init' or 'dense'")
        self.omega = float(kw.pop("omega", 1e-3))
        self.s_min = float(kw.pop("s_min", 0.1))
        self.s_max = float(kw.pop("s_max", 10.0))
        self.omega_max_ratio = float(kw.pop("omega_max_ratio", 10.0))
        self.beta = float(kw.pop("beta", 0.999))
        self.schedule_p = float(kw.pop("schedule_p", 0.0))
        self.t0 = float(kw.pop("T0", 1e5))
        self.f_min = float(kw.pop("f_min", 0.0))
        if kw:
            raise ValueError(f"unknown sphere_kwargs: {sorted(kw)}")
        if not 0.0 < self.s_min <= self.s_max:
            raise ValueError("sphere_kwargs need 0 < s_min <= s_max")
        self.active = self.log or self.mode is not None

    # ---- state -----------------------------------------------------------------
    def init(self, netdef, params):
        """Returns (params, RotState) for one estimator.  ``params`` change only with
        ``radius: dense`` (each layer is rescaled, which leaves the function as it is)."""
        layers = sphere_layers(netdef)
        dt = jax.tree_util.tree_leaves(params)[0].dtype
        torso = list(params["torso"])
        radii = []
        for l in layers:
            r = norm(torso[l])
            if self.radius == "dense":
                # an all-zero layer keeps radius 0, so ``step`` skips it for good
                live = r > 0
                r = jnp.where(live, jnp.asarray(dense_radius(torso[l]), dt), jnp.zeros((), dt))
                torso[l] = select(live, project(torso[l], r), torso[l])
            radii.append(r.astype(dt))
        return dict(params, torso=torso), RotState(tuple(radii), tuple(jnp.zeros((), dt) for _ in layers), jnp.zeros((), jnp.int32))

    def omega_t(self, t):
        """Target rotation at step ``t`` (float, counted from 1)."""
        if self.schedule_p == 0.0:
            return jnp.asarray(self.omega, t.dtype)
        return self.omega * jnp.maximum(self.f_min, jnp.power(1.0 + t / self.t0, -self.schedule_p))

    # ---- one step --------------------------------------------------------------
    def step(self, name: str, netdef, rs, old, new, z):
        """``old`` / ``new``: an estimator's parameters before / after its operator step;
        ``z``: its eligibility trace; ``rs``: its RotState (None when only logging).
        Returns (params, z, RotState, info)."""
        layers = sphere_layers(netdef)
        info = {}
        if not layers:
            return new, z, rs, info
        torso, ztorso = list(new["torso"]), list(z["torso"])
        v_new = []
        if rs is not None:
            t = rs.t + 1
            tf = t.astype(rs.radius[0].dtype)
        for i, l in enumerate(layers):
            theta, prop = old["torso"][l], new["torso"][l]
            delta = {k: prop[k] - theta[k] for k in ("w", "b")}
            out = prop
            # A layer whose radius is zero (a small layer can be ALL zeros after the sparse
            # init) has no direction: the stage leaves it to the optimizer, for good.
            on = rs.radius[i] > 0 if self.mode is not None else None
            if self.mode == "project":
                out = select(on, project(prop, rs.radius[i]), prop)
            elif self.mode in ("tangent", "servo"):
                radius = rs.radius[i]
                d = tangent(center(delta) if self.center else delta, theta)
                rot = _safe_div(norm(d), radius)
                s = jnp.ones((), rot.dtype)
                capped = jnp.zeros((), bool)
                if self.mode == "servo":
                    omega = self.omega_t(tf)
                    bc = 1.0 - jnp.power(jnp.asarray(self.beta, tf.dtype), tf - 1.0)
                    rbar = jnp.sqrt(_safe_div(rs.v[i], bc))
                    s = jnp.where(rbar > 0, jnp.clip(_safe_div(omega, rbar), self.s_min, self.s_max), 1.0)
                    cap = jnp.where(rot > 0, _safe_div(self.omega_max_ratio * omega, rot), jnp.inf)
                    capped = s > cap
                    s = jnp.minimum(s, cap).astype(rot.dtype)
                    v_new.append(self.beta * rs.v[i] + (1.0 - self.beta) * jnp.square(rot))
                    info[f"{name}_L{l}_gain"] = s.astype(jnp.float32)
                    info[f"{name}_L{l}_cap"] = capped.astype(jnp.float32)
                out = select(on, retract(theta, scale(s, d), radius), prop)
            if self.mode is not None:
                torso[l] = out
                if self.transport:
                    ztorso[l] = select(on, tangent(ztorso[l], out), ztorso[l])
            if self.log:
                info[f"{name}_L{l}_norm"] = norm(out).astype(jnp.float32)
                info[f"{name}_L{l}_rot"] = rotation(theta, out).astype(jnp.float32)
                info[f"{name}_L{l}_radial"] = radial_share(delta, theta).astype(jnp.float32)
        if self.mode is None:
            return new, z, rs, info
        rs = RotState(rs.radius, tuple(v_new) if v_new else rs.v, t)
        return dict(new, torso=torso), dict(z, torso=ztorso), rs, info


def forward(netdef, params, x):
    """Convenience for tests: all head outputs concatenated."""
    return jnp.concatenate([o.reshape(-1) for o in nets.net_apply(netdef, params, x)])
