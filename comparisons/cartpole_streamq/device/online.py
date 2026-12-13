"""Single device-resident Stream Q interaction shared by the CartPole experiments."""
import jax
import jax.numpy as jnp
from cartpole import transition


def update(agent, names, run_key, carry, reset_table, step_fn=transition, observe=lambda x: x, episode_metric=None):
    st, obs, action, raw, age, episode, t, buffer = carry
    final, reward, term, trunc = step_fn(raw, action, age)
    done = term | trunc
    key = jax.random.fold_in(run_key, t + 1)
    k1, k2 = jax.random.split(key)
    st, next_obs, scaled = agent.observe(st, observe(final), reward, term, trunc)
    st, next_action, info = agent.update(st, obs, action, scaled, next_obs, term, trunc,
                                         jnp.where(done, k1, key))

    def reset(_):
        reset_raw = reset_table[episode + 1]
        rst, reset_obs = agent.reset_obs(st, observe(reset_raw))
        rst, reset_act = agent.act(rst, reset_obs, k2)
        return rst, reset_obs, reset_act, reset_raw

    st, obs, action, raw = jax.lax.cond(done, reset,
        lambda _: (st, next_obs, next_action, final), operand=None)
    metric = age + 1 if episode_metric is None else episode_metric(age + 1, term)
    row = jnp.stack([jnp.where(done, metric, 0)] + [info[name] for name in names])
    buffer = buffer.at[t % 1000].set(row)
    return st, obs, action, raw, jnp.where(done, 0, age + 1), episode + done, t + 1, buffer
