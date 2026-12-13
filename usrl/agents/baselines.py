"""Reference agents outside the framework: batch deep RL run in streaming mode (DQN1,
SAC1, PPO1) and the uniform-random policy.  They follow the Agent protocol (same
runner, preprocessing and logging) but write their own ``update``: replay buffers,
target networks and batch losses do not fit the signal -> terms -> operator template.

These are the "stream barrier" baselines of stream-x v3 (arXiv 2410.14606v3,
Fig. 1b and App. E.1-E.4): CleanRL's DQN, SAC and PPO with the experience
buffer reduced to one transition and an update on every step.  They are
written as general algorithms, so the buffer can be made larger again:

* ``dqn``  -- CleanRL ``dqn.py`` / ``dqn_atari.py``.  Config: ``buffer_size``,
  ``batch_size``, ``learning_starts``, ``train_frequency``,
  ``target_update_interval``, ``tau``, ``lr``, ``adam_b1``/``adam_b2``/``adam_eps``,
  ``epsilon_start``/``epsilon_end``/``exploration_fraction``,
  ``clip_reward_sign`` (DQN's {-1, 0, +1} reward clipping), ``obs_scale``
  (1/255 for Atari), ``buffer_dtype``.
* ``sac``  -- CleanRL ``sac_continuous_action.py``: two critics with Polyak
  targets, tanh-squashed Gaussian actor (log-std in [-5, 2]) rescaled to the
  env bounds, automatic entropy tuning.  Config: ``buffer_size``,
  ``batch_size``, ``learning_starts``, ``q_lr``, ``policy_lr`` (default
  0.3 * q_lr, as in the paper), ``alpha_lr`` (default q_lr),
  ``policy_frequency``, ``target_network_frequency``, ``tau``, Adam params,
  ``autotune``/``alpha``.
* ``ppo``  -- CleanRL ``ppo_continuous_action.py`` (and ``ppo.py`` for discrete
  actions) with a rollout of ONE transition, one minibatch and one epoch.
  Config: ``lr`` (annealed linearly over the run when ``anneal_lr``),
  ``clip_coef``, ``clip_vloss``, ``ent_coef``, ``vf_coef``,
  ``max_grad_norm``, ``gae_lambda``, Adam params.  Longer rollouts are not
  implemented: they need a multi-epoch update every ``num_steps`` steps, which
  ``vmap`` over seeds would turn into an update on every step.

Shared semantics with CleanRL:

* ``t`` counts environment steps taken so far (CleanRL's zero-based
  ``global_step`` of the *next* step); the ε schedule, the random-action
  warm-up and the PPO learning-rate annealing all read it.
* Updates happen when the zero-based index of the current transition exceeds
  ``learning_starts`` and is a multiple of the train frequency; the next
  action is chosen with the updated parameters.
* Replay buffers store ``1 - terminated`` (bootstrap through truncation);
  PPO's one-step GAE does *not* bootstrap through truncation, like CleanRL.
* Batch losses are means over the batch, ``F.mse_loss`` style (no 1/2).
"""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .. import nets
from ..core.agent import Agent, linear_schedule, register_agent, tree_select

LOG_2PI = math.log(2 * math.pi)
tmap = jax.tree_util.tree_map


# --------------------------------------------------------------------------
# Adam and gradient-norm clipping, numerically identical to torch.optim.Adam and
# torch.nn.utils.clip_grad_norm_.  ``lr`` may be a traced value (annealing).
# --------------------------------------------------------------------------

class AdamState(NamedTuple):
    m: dict
    v: dict
    count: jax.Array


def adam_init(params) -> AdamState:
    z = tmap(jnp.zeros_like, params)
    return AdamState(z, tmap(jnp.zeros_like, params), jnp.zeros((), jnp.int32))


def adam_update(state: AdamState, params, grads, lr, b1: float = 0.9, b2: float = 0.999, eps: float = 1e-8):
    """One descent step (params - lr * m̂ / (sqrt(v̂) + ε))."""
    c = state.count + 1
    m = tmap(lambda m, g: b1 * m + (1.0 - b1) * g, state.m, grads)
    v = tmap(lambda v, g: b2 * v + (1.0 - b2) * jnp.square(g), state.v, grads)
    cf = c.astype(jnp.float32)
    bc1 = 1.0 - jnp.power(jnp.float32(b1), cf)
    bc2 = 1.0 - jnp.power(jnp.float32(b2), cf)

    def step(p, m, v):
        denom = jnp.sqrt(v) / jnp.sqrt(bc2).astype(p.dtype) + eps
        return p - (lr / bc1).astype(p.dtype) * m / denom

    return tmap(step, params, m, v), AdamState(m, v, c)


def global_norm(tree) -> jax.Array:
    return jnp.sqrt(sum(jnp.sum(jnp.square(x)) for x in jax.tree_util.tree_leaves(tree)))


def clip_by_global_norm(grads, max_norm: float):
    """``torch.nn.utils.clip_grad_norm_``: scale by max_norm / (norm + 1e-6) when that is < 1."""
    norm = global_norm(grads)
    coef = jnp.minimum(max_norm / (norm + 1e-6), 1.0)
    return tmap(lambda g: g * coef.astype(g.dtype), grads), norm


# --------------------------------------------------------------------------
# Replay buffer (ring buffer kept in the agent state; one per seed)
# --------------------------------------------------------------------------


class Replay(NamedTuple):
    obs: jax.Array
    act: jax.Array
    rew: jax.Array
    next_obs: jax.Array
    cont: jax.Array  # 1 - terminated (or 1 - done, see Agent.continuation)
    ptr: jax.Array
    size: jax.Array


def replay_init(capacity, obs_shape, act_shape, act_dtype, obs_dtype, dtype) -> Replay:
    return Replay(
        jnp.zeros((capacity, *obs_shape), obs_dtype),
        jnp.zeros((capacity, *act_shape), act_dtype),
        jnp.zeros((capacity,), dtype),
        jnp.zeros((capacity, *obs_shape), obs_dtype),
        jnp.zeros((capacity,), dtype),
        jnp.zeros((), jnp.int32),
        jnp.zeros((), jnp.int32),
    )


def replay_add(buf: Replay, s, a, r, s2, cont) -> Replay:
    i = buf.ptr
    cap = buf.rew.shape[0]
    return Replay(
        buf.obs.at[i].set(s.astype(buf.obs.dtype)),
        buf.act.at[i].set(jnp.asarray(a, buf.act.dtype)),
        buf.rew.at[i].set(jnp.asarray(r, buf.rew.dtype)),
        buf.next_obs.at[i].set(s2.astype(buf.next_obs.dtype)),
        buf.cont.at[i].set(jnp.asarray(cont, buf.cont.dtype)),
        (i + 1) % cap,
        jnp.minimum(buf.size + 1, cap),
    )


def replay_sample(buf: Replay, key, batch_size: int):
    """Uniform with replacement over the filled part (SB3 ``ReplayBuffer.sample``)."""
    idx = jax.random.randint(key, (batch_size,), 0, jnp.maximum(buf.size, 1))
    return buf.obs[idx], buf.act[idx], buf.rew[idx], buf.next_obs[idx], buf.cont[idx]


def _buffer_dtype(cfg, dtype):
    name = cfg.get("buffer_dtype")
    return dtype if name is None else jnp.dtype(name)


def _adam_kw(cfg, default_eps=1e-8):
    return dict(
        b1=float(cfg.get("adam_b1", 0.9)),
        b2=float(cfg.get("adam_b2", 0.999)),
        eps=float(cfg.get("adam_eps", default_eps)),
    )


# --------------------------------------------------------------------------
# DQN
# --------------------------------------------------------------------------


@register_agent("dqn")
class DQN(Agent):
    def __init__(self, cfg, spec):
        cfg = dict(cfg)
        cfg.setdefault("normalize_obs", False)
        cfg.setdefault("reward_scaling", None)
        super().__init__(cfg, spec)
        if spec.action_kind != "discrete":
            raise ValueError("dqn needs a discrete action space")
        self.netdef = nets.make_netdef(
            cfg.get("arch", "mlp"), self.net_obs_shape, [spec.n_actions], cfg.get("hidden", (128, 128)),
            bool(cfg.get("layer_norm", False)), cfg.get("activation", "relu"),
        )
        self.buffer_size = int(cfg.get("buffer_size", 1))
        self.batch_size = int(cfg.get("batch_size", 1))
        self.learning_starts = int(cfg.get("learning_starts", 1))
        self.train_frequency = int(cfg.get("train_frequency", 1))
        self.target_interval = int(cfg.get("target_update_interval", 1000))
        self.tau = float(cfg.get("tau", 1.0))
        self.lr = float(cfg.get("lr", 1e-4))
        self.adam = _adam_kw(cfg)
        self.sign_rewards = bool(cfg.get("clip_reward_sign", False))
        self.obs_scale = float(cfg.get("obs_scale", 1.0))
        self.eps_start = float(cfg.get("epsilon_start", 1.0))
        self.eps_end = float(cfg.get("epsilon_end", 0.01))
        self.eps_duration = float(cfg.get("exploration_fraction", 0.1)) * float(cfg["total_steps"])

    def init_learner(self, key):
        params = nets.init_net(key, self.netdef, bias_init="torch", dtype=self.dtype)
        buf = replay_init(self.buffer_size, self.net_obs_shape, (), jnp.int32, _buffer_dtype(self.cfg, self.dtype), self.dtype)
        return {"params": params, "target": params, "opt": adam_init(params), "buf": buf, "t": jnp.zeros((), jnp.int32)}

    def q(self, params, obs):
        return nets.net_apply(self.netdef, params, obs.astype(self.dtype) * self.obs_scale)[0]

    def act(self, state, obs, key):
        eps = linear_schedule(self.eps_start, self.eps_end, self.eps_duration, state["t"])
        k1, k2 = jax.random.split(key)
        greedy = jnp.argmax(self.q(state["params"], obs)).astype(jnp.int32)
        rand = jax.random.randint(k2, (), 0, self.spec.n_actions, jnp.int32)
        return state, jnp.where(jax.random.uniform(k1) < eps, rand, greedy)

    def update(self, state, s, a, r, s2, terminated, truncated, key):
        g = state["t"]
        k_sample, k_act = jax.random.split(key)
        if self.sign_rewards:
            r = jnp.sign(r)
        buf = replay_add(state["buf"], s, a, r, s2, self.continuation(terminated, truncated))
        obs, act, rew, nobs, cont = replay_sample(buf, k_sample, self.batch_size)
        q_all = jax.vmap(self.q, (None, 0))
        target_max = jnp.max(q_all(state["target"], nobs), axis=-1)
        y = jax.lax.stop_gradient(rew + self.gamma * target_max * cont)

        def loss_fn(p):
            qa = jnp.take_along_axis(q_all(p, obs), act[:, None], axis=-1)[:, 0]
            return jnp.mean(jnp.square(y - qa)), qa

        (loss, qa), grads = jax.value_and_grad(loss_fn, has_aux=True)(state["params"])
        new_params, new_opt = adam_update(state["opt"], state["params"], grads, self.lr, **self.adam)
        learn = g > self.learning_starts
        train = jnp.logical_and(learn, g % self.train_frequency == 0)
        params = tree_select(train, new_params, state["params"])
        opt = tree_select(train, new_opt, state["opt"])
        sync = jnp.logical_and(learn, g % self.target_interval == 0)
        target = jax.tree_util.tree_map(
            lambda p, tp: jnp.where(sync, self.tau * p + (1.0 - self.tau) * tp, tp), params, state["target"]
        )
        state = dict(state, params=params, target=target, opt=opt, buf=buf, t=g + 1)
        state, a2 = self.act(state, s2, k_act)
        info = {
            "loss": jnp.where(train, loss, 0.0).astype(jnp.float32),
            "q": jnp.mean(qa).astype(jnp.float32),
            "abs_td": jnp.mean(jnp.abs(y - qa)).astype(jnp.float32),
        }
        return state, a2, info


# --------------------------------------------------------------------------
# SAC
# --------------------------------------------------------------------------


@register_agent("sac")
class SAC(Agent):
    LOG_STD_MIN, LOG_STD_MAX = -5.0, 2.0

    def __init__(self, cfg, spec):
        cfg = dict(cfg)
        cfg.setdefault("normalize_obs", False)
        cfg.setdefault("reward_scaling", None)
        super().__init__(cfg, spec)
        if spec.action_kind != "continuous":
            raise ValueError("sac needs a continuous action space")
        n = spec.action_dim
        hidden = cfg.get("hidden", (256, 256))
        act_fn = cfg.get("activation", "relu")
        ln = bool(cfg.get("layer_norm", False))
        obs_dim = int(math.prod(self.net_obs_shape))
        self.pi_def = nets.make_netdef("mlp", (obs_dim,), [n, n], hidden, ln, act_fn)
        self.q_def = nets.make_netdef("mlp", (obs_dim + n,), [1], hidden, ln, act_fn)
        low = jnp.asarray(spec.action_low, self.dtype)
        high = jnp.asarray(spec.action_high, self.dtype)
        self.low, self.high = low, high
        self.scale, self.bias = (high - low) / 2.0, (high + low) / 2.0
        self.buffer_size = int(cfg.get("buffer_size", 1))
        self.batch_size = int(cfg.get("batch_size", 1))
        self.learning_starts = int(cfg.get("learning_starts", 1))
        self.q_lr = float(cfg.get("q_lr", 1e-3))
        self.policy_lr = float(cfg.get("policy_lr", 0.3 * self.q_lr))
        self.alpha_lr = float(cfg.get("alpha_lr", self.q_lr))
        self.policy_frequency = int(cfg.get("policy_frequency", 1))
        self.target_frequency = int(cfg.get("target_network_frequency", 1))
        self.tau = float(cfg.get("tau", 0.005))
        self.autotune = bool(cfg.get("autotune", True))
        self.alpha0 = float(cfg.get("alpha", 0.2))
        self.target_entropy = -float(n)
        self.adam = _adam_kw(cfg)

    def init_learner(self, key):
        k1, k2, k3 = jax.random.split(key, 3)
        pi = nets.init_net(k1, self.pi_def, bias_init="torch", dtype=self.dtype)
        q = {"q1": nets.init_net(k2, self.q_def, bias_init="torch", dtype=self.dtype),
             "q2": nets.init_net(k3, self.q_def, bias_init="torch", dtype=self.dtype)}
        log_alpha = jnp.asarray(0.0 if self.autotune else math.log(self.alpha0), self.dtype)
        buf = replay_init(self.buffer_size, (int(math.prod(self.net_obs_shape)),), (self.spec.action_dim,),
                          self.dtype, _buffer_dtype(self.cfg, self.dtype), self.dtype)
        return {
            "pi": pi, "q": q, "q_target": q, "log_alpha": log_alpha,
            "pi_opt": adam_init(pi), "q_opt": adam_init(q), "a_opt": adam_init(log_alpha),
            "buf": buf, "t": jnp.zeros((), jnp.int32),
        }

    def _sample(self, pi, obs, key):
        mean, log_std = nets.net_apply(self.pi_def, pi, obs.reshape(-1))
        log_std = jnp.tanh(log_std)
        log_std = self.LOG_STD_MIN + 0.5 * (self.LOG_STD_MAX - self.LOG_STD_MIN) * (log_std + 1.0)
        std = jnp.exp(log_std)
        x = mean + std * jax.random.normal(key, mean.shape, mean.dtype)
        y = jnp.tanh(x)
        action = y * self.scale + self.bias
        logp = -0.5 * jnp.square((x - mean) / std) - log_std - 0.5 * LOG_2PI
        logp = logp - jnp.log(self.scale * (1.0 - jnp.square(y)) + 1e-6)
        return action, jnp.sum(logp)

    def _q(self, qp, obs, a):
        return nets.net_apply(self.q_def, qp, jnp.concatenate([obs.reshape(-1), a]))[0][0]

    def _sample_batch(self, pi, obs, key):
        return jax.vmap(self._sample, (None, 0, 0))(pi, obs, jax.random.split(key, obs.shape[0]))

    def act(self, state, obs, key):
        k1, k2 = jax.random.split(key)
        a_pi, _ = self._sample(state["pi"], obs, k1)
        a_rand = jax.random.uniform(k2, (self.spec.action_dim,), self.dtype, self.low, self.high)
        return state, jnp.where(state["t"] < self.learning_starts, a_rand, a_pi)

    def update(self, state, s, a, r, s2, terminated, truncated, key):
        g = state["t"]
        ks, kt, kp, ka, kact = jax.random.split(key, 5)
        buf = replay_add(state["buf"], s.reshape(-1), a, r, s2.reshape(-1), self.continuation(terminated, truncated))
        obs, act, rew, nobs, cont = replay_sample(buf, ks, self.batch_size)
        alpha = jnp.exp(state["log_alpha"])
        qb = jax.vmap(self._q, (None, 0, 0))

        # critic
        na, nlogp = self._sample_batch(state["pi"], nobs, kt)
        qt = jnp.minimum(qb(state["q_target"]["q1"], nobs, na), qb(state["q_target"]["q2"], nobs, na)) - alpha * nlogp
        y = jax.lax.stop_gradient(rew + cont * self.gamma * qt)

        def q_loss(qp):
            q1, q2 = qb(qp["q1"], obs, act), qb(qp["q2"], obs, act)
            return jnp.mean(jnp.square(q1 - y)) + jnp.mean(jnp.square(q2 - y)), q1

        (ql, q1v), qg = jax.value_and_grad(q_loss, has_aux=True)(state["q"])
        q_new, q_opt_new = adam_update(state["q_opt"], state["q"], qg, self.q_lr, **self.adam)

        # actor (with the updated critics), then the temperature
        def pi_loss(pp):
            pa, plogp = self._sample_batch(pp, obs, kp)
            qmin = jnp.minimum(qb(q_new["q1"], obs, pa), qb(q_new["q2"], obs, pa))
            return jnp.mean(alpha * plogp - qmin), plogp

        (pl, _), pg = jax.value_and_grad(pi_loss, has_aux=True)(state["pi"])
        pi_new, pi_opt_new = adam_update(state["pi_opt"], state["pi"], pg, self.policy_lr, **self.adam)
        _, alogp = self._sample_batch(pi_new, obs, ka)
        alogp = jax.lax.stop_gradient(alogp)
        ag = jax.grad(lambda la: jnp.mean(-jnp.exp(la) * (alogp + self.target_entropy)))(state["log_alpha"])
        la_new, a_opt_new = adam_update(state["a_opt"], state["log_alpha"], ag, self.alpha_lr, **self.adam)

        learn = g > self.learning_starts
        do_pi = jnp.logical_and(learn, g % self.policy_frequency == 0)
        do_alpha = jnp.logical_and(do_pi, self.autotune)
        q_p = tree_select(learn, q_new, state["q"])
        do_sync = jnp.logical_and(learn, g % self.target_frequency == 0)
        q_t = jax.tree_util.tree_map(
            lambda p, tp: jnp.where(do_sync, self.tau * p + (1.0 - self.tau) * tp, tp), q_p, state["q_target"]
        )
        state = dict(
            state,
            q=q_p, q_opt=tree_select(learn, q_opt_new, state["q_opt"]), q_target=q_t,
            pi=tree_select(do_pi, pi_new, state["pi"]), pi_opt=tree_select(do_pi, pi_opt_new, state["pi_opt"]),
            log_alpha=jnp.where(do_alpha, la_new, state["log_alpha"]),
            a_opt=tree_select(do_alpha, a_opt_new, state["a_opt"]),
            buf=buf, t=g + 1,
        )
        state, a2 = self.act(state, s2, kact)
        info = {
            "q_loss": jnp.where(learn, ql, 0.0).astype(jnp.float32),
            "q": jnp.mean(q1v).astype(jnp.float32),
            "alpha": alpha.astype(jnp.float32),
            "pi_loss": jnp.where(do_pi, pl, 0.0).astype(jnp.float32),
        }
        return state, a2, info


# --------------------------------------------------------------------------
# PPO with a one-transition rollout
# --------------------------------------------------------------------------


@register_agent("ppo")
class PPO(Agent):
    def __init__(self, cfg, spec):
        cfg = dict(cfg)
        cfg.setdefault("bootstrap_on_truncation", False)  # CleanRL: next_done = term | trunc
        super().__init__(cfg, spec)
        if int(cfg.get("num_steps", 1)) != 1:
            raise ValueError("ppo is implemented for a one-transition rollout only (num_steps=1)")
        self.discrete = spec.action_kind == "discrete"
        arch, hidden = cfg.get("arch", "mlp"), cfg.get("hidden", (64, 64))
        ln, act_fn = bool(cfg.get("layer_norm", False)), cfg.get("activation", "tanh")
        n_out = spec.n_actions if self.discrete else spec.action_dim
        self.actor_def = nets.make_netdef(arch, self.net_obs_shape, [n_out], hidden, ln, act_fn)
        self.critic_def = nets.make_netdef(arch, self.net_obs_shape, [1], hidden, ln, act_fn)
        self.lr = float(cfg.get("lr", 3e-4))
        self.anneal = bool(cfg.get("anneal_lr", True))
        self.total = float(cfg["total_steps"])
        self.clip = float(cfg.get("clip_coef", 0.2))
        self.clip_vloss = bool(cfg.get("clip_vloss", True))
        self.ent_coef = float(cfg.get("ent_coef", 0.0))
        self.vf_coef = float(cfg.get("vf_coef", 0.5))
        self.max_grad_norm = float(cfg.get("max_grad_norm", 0.5))
        self.gae_lambda = float(cfg.get("gae_lambda", 0.95))  # no effect with one-step rollouts
        self.adam = _adam_kw(cfg, default_eps=1e-5)

    def init_learner(self, key):
        k1, k2 = jax.random.split(key)
        actor = nets.init_net_orthogonal(k1, self.actor_def, math.sqrt(2.0), (0.01,), self.dtype)
        critic = nets.init_net_orthogonal(k2, self.critic_def, math.sqrt(2.0), (1.0,), self.dtype)
        params = {"actor": actor, "critic": critic}
        if not self.discrete:
            params["logstd"] = jnp.zeros((self.spec.action_dim,), self.dtype)
        return {"params": params, "opt": adam_init(params), "t": jnp.zeros((), jnp.int32)}

    def value(self, params, obs):
        return nets.net_apply(self.critic_def, params["critic"], obs)[0][0]

    def _logp_ent(self, params, obs, a):
        out = nets.net_apply(self.actor_def, params["actor"], obs)[0]
        if self.discrete:
            logits = jax.nn.log_softmax(out)
            return logits[a], -jnp.sum(jnp.exp(logits) * logits)
        logstd = params["logstd"]
        logp = jnp.sum(-0.5 * jnp.square((a - out) * jnp.exp(-logstd)) - logstd - 0.5 * LOG_2PI)
        return logp, jnp.sum(0.5 + 0.5 * LOG_2PI + logstd)

    def act(self, state, obs, key):
        out = nets.net_apply(self.actor_def, state["params"]["actor"], obs)[0]
        if self.discrete:
            return state, jax.random.categorical(key, out).astype(jnp.int32)
        std = jnp.exp(state["params"]["logstd"])
        return state, out + std * jax.random.normal(key, out.shape, out.dtype)

    def update(self, state, s, a, r, s2, terminated, truncated, key):
        g = state["t"]
        params = state["params"]
        old_logp, _ = jax.lax.stop_gradient(self._logp_ent(params, s, a))
        old_v = jax.lax.stop_gradient(self.value(params, s))
        next_v = jax.lax.stop_gradient(self.value(params, s2))
        adv = r + self.gamma * next_v * self.continuation(terminated, truncated) - old_v
        ret = adv + old_v

        def loss_fn(p):
            logp, ent = self._logp_ent(p, s, a)
            ratio = jnp.exp(logp - old_logp)
            pg = jnp.maximum(-adv * ratio, -adv * jnp.clip(ratio, 1.0 - self.clip, 1.0 + self.clip))
            v = self.value(p, s)
            v_unclipped = jnp.square(v - ret)
            if self.clip_vloss:
                v_clipped = old_v + jnp.clip(v - old_v, -self.clip, self.clip)
                v_loss = 0.5 * jnp.maximum(v_unclipped, jnp.square(v_clipped - ret))
            else:
                v_loss = 0.5 * v_unclipped
            return pg - self.ent_coef * ent + self.vf_coef * v_loss, ent

        (loss, ent), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
        grads, gnorm = clip_by_global_norm(grads, self.max_grad_norm)
        lr = self.lr * (1.0 - g.astype(jnp.float32) / self.total) if self.anneal else self.lr
        params, opt = adam_update(state["opt"], params, grads, lr, **self.adam)
        state = dict(state, params=params, opt=opt, t=g + 1)
        state, a2 = self.act(state, s2, key)
        info = {
            "abs_td": jnp.abs(adv).astype(jnp.float32),
            "v": old_v.astype(jnp.float32),
            "entropy": ent.astype(jnp.float32),
            "grad_norm": gnorm.astype(jnp.float32),
        }
        return state, a2, info


@register_agent("random")
class RandomAgent(Agent):
    """Uniform-random policy; used for random-score normalization of every task."""

    def __init__(self, cfg, spec):
        super().__init__(dict(cfg, normalize_obs=False, reward_scaling=None), spec)
        self.low = jnp.asarray(spec.action_low or (-1.0,), jnp.float32)
        self.high = jnp.asarray(spec.action_high or (1.0,), jnp.float32)

    def init_learner(self, key):
        return {}

    def act(self, state, obs, key):
        if self.spec.action_kind == "discrete":
            return state, jax.random.randint(key, (), 0, self.spec.n_actions, jnp.int32)
        return state, jax.random.uniform(key, (self.spec.action_dim,), jnp.float32, self.low, self.high)

    def update(self, state, s, a, r, s2, terminated, truncated, key):
        state, a2 = self.act(state, s2, key)
        return state, a2, {"reward": jnp.asarray(r, jnp.float32)}
