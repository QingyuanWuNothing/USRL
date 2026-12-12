"""Classic-control dynamics in float32; the runner applies the configured time limit."""
import jax.numpy as jnp
import math


def mountain_car(s, action):
    x, v = s
    v = jnp.clip(v + .001 * (action - 1) - .0025 * jnp.cos(3*x), -.07, .07)
    x = jnp.clip(x + v, -1.2, .6)
    v = jnp.where((x <= -1.2) & (v < 0), 0., v)
    return jnp.stack([x, v]), jnp.float32(-1), (x >= .5) & (v >= 0)


def acrobot_obs(s):
    a,b,u,v = s
    return jnp.stack([jnp.cos(a), jnp.sin(a), jnp.cos(b), jnp.sin(b), u, v])


def acrobot(s, action):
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
    return final, jnp.where(goal, 0., -1.), goal


def cartpole(state, action):
    x, v, theta, omega = state
    c, s = jnp.cos(theta), jnp.sin(theta)
    force = jnp.where(action == 1, 10., -10.)
    temp = (force + .05 * omega**2 * s) / 1.1
    angular = (9.8 * s - c * temp) / (.5 * (4. / 3. - .1 * c**2 / 1.1))
    linear = temp - .05 * angular * c / 1.1
    final = jnp.stack((x + .02*v, v + .02*linear, theta + .02*omega, omega + .02*angular))
    terminated = (jnp.abs(final[0]) > 2.4) | (jnp.abs(final[2]) > 12*math.pi/180)
    return final, jnp.float32(1.), terminated
