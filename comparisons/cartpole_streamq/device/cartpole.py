"""Device CartPole with explicit final observation and Gymnasium reset sequence."""
import jax.numpy as jnp
import numpy as np


def resets(seed, count):
    return np.random.default_rng(seed).uniform(-.05, .05, (count, 4)).astype(np.float32)


def transition(state, action, age):
    x, v, theta, omega = state
    c, s = jnp.cos(theta), jnp.sin(theta)
    force = jnp.where(action == 1, 10., -10.)
    temp = (force + .05 * omega**2 * s) / 1.1
    angular = (9.8 * s - c * temp) / (.5 * (4. / 3. - .1 * c**2 / 1.1))
    linear = temp - .05 * angular * c / 1.1
    final = jnp.stack((x + .02*v, v + .02*linear, theta + .02*omega, omega + .02*angular))
    terminated = (jnp.abs(final[0]) > 2.4) | (jnp.abs(final[2]) > 12*np.pi/180)
    return final, jnp.float32(1.), terminated, age + 1 >= 1000
