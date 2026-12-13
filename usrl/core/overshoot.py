"""Overshoot measurement pass: a logging-only diagnostic for the critic's update.

Switched on by ``agent.overshoot_diagnostics: true`` (off by default) for ``stream_q`` and
``stream_ac``, with any optimizer preset.  It reads the update and changes nothing in it:
parameters, traces and actions are the same with the key on or off.

Per step, for the transition (s, a, r, s′) and the critic's parameters θ → θ⁺::

    δ   = r + γ·c·B[f_θ](s′)  − f_θ(s, a)          the TD error the update used
    δ⁺  = r + γ·c·B[f_θ⁺](s′) − f_θ⁺(s, a)         same transition and target definition
    xi  = (δ − δ⁺)/δ                               realized overshoot: 0 = nothing removed,
                                                   1 = error removed exactly, > 1 = overshoot,
                                                   < 0 = the update made |δ| larger
    Δθ  = θ⁺ − θ                                   the applied displacement, reported by the
                                                   operator (any preset, any placement)
    h(θ) = f_θ(s, a) − γ·c·B[f_θ](s′)              differentiated through the bootstrap target
    xi_jvp = jvp(h, Δθ)/δ                          first-order prediction of xi (forward mode)
    κ      = jvp(h, z ⊘ D)                         contraction per unit step along the traced
                                                   direction; xi_jvp = step·κ·δ̃/δ when the
                                                   update is step·δ̃·z ⊘ D (no momentum, no
                                                   untraced term)

and the surrogates other rules use in place of κ, each turned into the xi it predicts for
the step that was actually taken (step = lr·α, δ̃ = δ after the ERROR transforms)::

    xi_obgd = step·κ_obgd·max(|δ̃|, 1)·‖z ⊘ D‖₁     ObGD's bound on |xi|.  It is a bound only
                                                   if ‖∇f(s,a) − γ·c·∇B[f](s′)‖∞ ≤ κ_obgd·max(|δ̃|,1)
    xi_int  = step·sqrt(σ̄·<z, z ⊘ D>)·δ̃/δ          Intentional (σ̄ = its EMA of <g, g ⊘ D>)
    xi_zz   = step·<z, z ⊘ D>·δ̃/δ                  implicit TD(λ) / Intentional without σ̄
    xi_ks   = step·k_s·δ̃/δ                         state-only floor k_s = max(<w,g>, <g,Pg>)

What is logged (``diagnostics.csv`` holds interval means over *all* steps; see ``COLUMNS``).
Means of ratios are fragile: xi is undefined at δ = 0 and heavy-tailed near it.  So

* steps with |δ| ≤ ``overshoot_tol`` are masked out of every ratio and rate, and
  ``ov_valid`` is the fraction of steps kept: divide a ratio or rate column by it to get
  the mean over valid steps;
* ratios are clipped to ±``overshoot_clip`` before averaging (``ov_rate_xi_clipped``
  says how often that binds); the rates use the unclipped values;
* the components are logged too, so that the δ²-weighted overshoot
  Σδ(δ−δ⁺)/Σδ² = ``ov_d_real``/``ov_d2`` (and ``ov_d_jvp``/``ov_d2``) needs no per-step ratio;
* second moments (``*_sq``) and cross moments with the realized xi (``*_x``) give each
  surrogate's Pearson correlation and RMSE against xi from interval means
  (``usrl.analysis.overshoot``).

How it stays out of the way: the measurement *replays* the critic's update on copies of
its inputs taken behind an optimization barrier (``shadow_step``) and reads no
intermediate of the real update.  Sharing intermediates would be cheaper, but an extra
consumer changes how XLA fuses the real update and with it the last bits of the
parameters.  Cost per step: the critic's gradient and operator a second time, one forward
at s and s′ for δ⁺, one linearization and two tangent passes.

Limits: the transition's own δ only (nothing about other states); with a max backup the
argmax may switch between θ and θ⁺, which the first-order prediction ignores; not defined
under PopArt.  With differential TD the bias b is part of the value, so its change is
included in both xi and xi_jvp.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from ..config import num
from . import signals as S

SURROGATES = ("jvp", "obgd", "int", "zz", "ks")

COLUMNS = {
    "ov_valid": "fraction of steps with |δ| > overshoot_tol; the denominator of every ratio and rate below",
    "ov_d2": "δ²",
    "ov_d_real": "δ·(δ − δ⁺); ov_d_real/ov_d2 is the δ²-weighted realized xi",
    "ov_d_jvp": "δ·jvp(h, Δθ); ov_d_jvp/ov_d2 is the δ²-weighted first-order xi",
    "ov_xi": "realized xi = (δ − δ⁺)/δ, masked and clipped",
    "ov_xi_sq": "square of the masked, clipped xi",
    **{f"ov_xi_{k}": f"{d}, masked and clipped" for k, d in (
        ("jvp", "first-order xi = jvp(h, Δθ)/δ"),
        ("obgd", "ObGD's bound step·κ_obgd·max(|δ̃|,1)·‖z ⊘ D‖₁"),
        ("int", "Intentional's prediction step·sqrt(σ̄·<z, z ⊘ D>)·δ̃/δ"),
        ("zz", "implicit-TD(λ) prediction step·<z, z ⊘ D>·δ̃/δ"),
        ("ks", "state-only prediction step·k_s·δ̃/δ"))},
    **{f"ov_xi_{k}_sq": f"square of ov_xi_{k}'s per-step value" for k in SURROGATES},
    **{f"ov_xi_{k}_x": f"ov_xi_{k}'s per-step value times the realized xi" for k in SURROGATES},
    "ov_kappa": "κ = jvp(h, z ⊘ D) (all steps)",
    "ov_ks": "k_s = max(<w, g>, <g, P g>) (all steps)",
    "ov_zz": "<z, z ⊘ D> (all steps)",
    "ov_z_l1": "‖z ⊘ D‖₁ (all steps)",
    "ov_rate_kappa_neg": "κ < 0: the traced direction increases |δ| for any step size (all steps)",
    "ov_rate_kappa_gt_ks": "κ > k_s: the state-only floor underestimates the contraction (all steps)",
    "ov_rate_xi_gt1": "realized xi > 1 (overshoot), unclipped",
    "ov_rate_xi_neg": "realized xi < 0, unclipped",
    "ov_rate_jvp_gt1": "first-order xi > 1, unclipped",
    "ov_rate_obgd_violated": "|first-order xi| > ObGD's bound: ObGD's gradient assumption failed on this step",
    "ov_rate_xi_clipped": "|realized xi| > overshoot_clip",
}


def check_supported(agent):
    if not agent.overshoot_supported or agent.critic not in agent.ops:
        raise ValueError("overshoot_diagnostics is implemented for the critic of stream_q and stream_ac "
                         f"(a scalar TD error applied by the update operator), not for {agent.registry_name!r}")
    if S.popart_enabled(agent):
        raise ValueError("overshoot_diagnostics is not defined under PopArt: the target statistics move every step")


def init_state(agent, state: dict) -> dict:
    return dict(state, overshoot_sigma=jnp.zeros((), agent.dtype))   # the diagnostic's own copy of Intentional's σ̄


def surrogates(probe, sigma_bar, delta, kappa_obgd=2.0, tol=1e-6):
    """Each surrogate's predicted xi for the applied step.  Returns (dict, valid)."""
    valid = jnp.abs(delta) > tol
    ratio = jnp.where(valid, probe["delta"] / jnp.where(valid, delta, 1.0), 0.0)
    step = probe["scale"]
    return {
        "obgd": step * kappa_obgd * jnp.maximum(jnp.abs(probe["delta"]), 1.0) * probe["z_l1"],
        "int": step * jnp.sqrt(jnp.maximum(sigma_bar * probe["zz"], 0.0)) * ratio,
        "zz": step * probe["zz"] * ratio,
        "ks": step * probe["ks"] * ratio,
    }, valid


def shadow_step(agent, state, tr, a2, key):
    """Replay the critic's update of ``Agent.update`` on ``state`` (the agent state just
    before ``signal``) and return the unmasked per-step values: δ, δ⁺, xi, the first-order
    xi, κ, every surrogate's xi, the operator's probe and the parameters before / after.
    Nothing is written back: this is a second, independent copy of the update."""
    name, cfg, dt = agent.critic, agent.cfg, agent.dtype
    state, sig = agent.signal(state, tr, a2, key)
    if sig.td is None:
        raise ValueError(f"{type(agent).__name__}.signal does not provide Signal.td")
    state, terms, _ = agent.terms(state, tr, sig, key)
    after, op_info, probe = agent.apply(state, {name: terms[name]}, probe=name)
    after = S.update_center(agent, after, sig.delta, op_info[name + "_step_size"], sig.reset)
    theta, theta_new = state[name], after[name]
    delta = jnp.asarray(sig.delta, dt)

    delta_new = sig.td.delta(theta_new, after)
    _, tangent = jax.linearize(sig.td.residual, theta)
    drop_jvp = tangent(probe["dtheta"])                 # first-order δ − δ⁺
    if S.center_enabled(agent):                         # the bias b is part of the value
        drop_jvp = drop_jvp + (1.0 - agent.gamma * tr.cont) * (after["center_b"] - state["center_b"])
    kappa = tangent(probe["w"])

    gl, t = probe["gl"], probe["t"]
    sigma_raw = state["overshoot_sigma"] + (1.0 - gl) * (probe["gg"] - state["overshoot_sigma"])   # as GLOBAL["intentional"]
    sigma_bar = sigma_raw / (1.0 - jnp.power(gl, t))
    pred, valid = surrogates(probe, sigma_bar, delta, num(cfg.get("overshoot_obgd_kappa", 2.0)), num(cfg.get("overshoot_tol", 1e-6)))
    safe = jnp.where(valid, delta, 1.0)
    return {"delta": delta, "delta_new": delta_new, "valid": valid, "xi": (delta - delta_new) / safe,
            "drop_jvp": drop_jvp, "kappa": kappa, "pred": {"jvp": drop_jvp / safe, **pred}, "probe": probe,
            "sigma_raw": sigma_raw.astype(dt), "theta": theta, "theta_new": theta_new}


def measure(agent, state, tr, a2, key, after):
    """The logged columns of one step.  ``state`` is the agent state just before
    ``signal``, ``after`` the state once the real update is done; returns ``after`` with
    the diagnostic's own statistic advanced, and the info dict.

    The measurement replays the critic's update on copies taken behind an optimization
    barrier and reads no intermediate of the real update, so that switching it on leaves
    the compiled training computation, and hence every parameter and action, unchanged."""
    state, tr, a2 = jax.lax.optimization_barrier((state, tr, a2))
    v = shadow_step(agent, state, tr, a2, key)
    clip = num(agent.cfg.get("overshoot_clip", 10.0))
    valid, xi, delta, probe, kappa, pred = v["valid"], v["xi"], v["delta"], v["probe"], v["kappa"], v["pred"]

    f32 = lambda x: jnp.asarray(x, jnp.float32)
    masked = lambda x: jnp.where(valid, jnp.clip(x, -clip, clip), 0.0)
    rate = lambda c: f32(jnp.logical_and(valid, c))
    xc = masked(xi)
    info = {
        "ov_valid": f32(valid),
        "ov_d2": f32(jnp.square(delta)),
        "ov_d_real": f32(delta * (delta - v["delta_new"])),
        "ov_d_jvp": f32(delta * v["drop_jvp"]),
        "ov_xi": f32(xc),
        "ov_xi_sq": f32(jnp.square(xc)),
        "ov_kappa": f32(kappa),
        "ov_ks": f32(probe["ks"]),
        "ov_zz": f32(probe["zz"]),
        "ov_z_l1": f32(probe["z_l1"]),
        "ov_rate_kappa_neg": f32(kappa < 0),
        "ov_rate_kappa_gt_ks": f32(kappa > probe["ks"]),
        "ov_rate_xi_gt1": rate(xi > 1.0),
        "ov_rate_xi_neg": rate(xi < 0.0),
        "ov_rate_jvp_gt1": rate(pred["jvp"] > 1.0),
        "ov_rate_obgd_violated": rate(jnp.abs(pred["jvp"]) > pred["obgd"]),
        "ov_rate_xi_clipped": rate(jnp.abs(xi) > clip),
    }
    for k in SURROGATES:
        pc = masked(pred[k])
        info[f"ov_xi_{k}"], info[f"ov_xi_{k}_sq"], info[f"ov_xi_{k}_x"] = f32(pc), f32(jnp.square(pc)), f32(pc * xc)
    assert set(info) == set(COLUMNS)
    return dict(after, overshoot_sigma=v["sigma_raw"]), info
