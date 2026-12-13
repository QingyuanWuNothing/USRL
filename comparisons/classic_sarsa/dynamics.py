"""Device transitions for Gymnasium's two remaining classic3 tasks."""
import jax.numpy as jnp
import numpy as np


def reset_states(task, seed, count):
    rng = np.random.default_rng(seed)
    if task == "MountainCar-v0":
        return np.stack([rng.uniform(-.6, -.4, count), np.zeros(count)], axis=1).astype("float32")
    assert task == "Acrobot-v1"
    return rng.uniform(-.1, .1, (count, 4)).astype("float32")


def mountain_car(s, action, age):
    x, v = s
    v = jnp.clip(v + .001 * (action - 1) - .0025 * jnp.cos(3*x), -.07, .07)
    x = jnp.clip(x + v, -1.2, .6)
    v = jnp.where((x <= -1.2) & (v < 0), 0., v)
    return jnp.stack([x, v]), jnp.float32(-1), (x >= .5) & (v >= 0), age+1 >= 1000


def acrobot_obs(s):
    a,b,u,v = s
    return jnp.stack([jnp.cos(a), jnp.sin(a), jnp.cos(b), jnp.sin(b), u, v])


def acrobot(s, action, age):
    def derivative(state):
        a,b,u,v = state
        c,h = jnp.cos(b), jnp.sin(b)
        d1, d2 = 3.5+c, 1.25+.5*c
        p2 = 4.9*jnp.sin(a+b)
        p1 = -.5*v*v*h - u*v*h + 14.7*jnp.sin(a) + p2
        dv = (action-1 + d2/d1*p1 - .5*u*u*h - p2)/(1.25-d2*d2/d1)
        return jnp.stack([u,v,-(d2*dv+p1)/d1,dv])
    k1 = derivative(s)
    k2 = derivative(s+.1*k1)
    k3 = derivative(s+.1*k2)
    k4 = derivative(s+.2*k3)
    final = s + (.2/6)*(k1+2*k2+2*k3+k4)
    angles = (final[:2]+jnp.pi)%(2*jnp.pi)-jnp.pi
    limits = jnp.array([4*jnp.pi, 9*jnp.pi])
    final = jnp.concatenate([angles, jnp.clip(final[2:], -limits, limits)])
    goal = -jnp.cos(final[0])-jnp.cos(final[0]+final[1]) > 1.
    return final, jnp.where(goal, 0., -1.), goal, age+1 >= 1000
