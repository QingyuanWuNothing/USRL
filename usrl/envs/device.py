"""Functional environments for device-resident training. Step returns the final observation."""
from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp

from ..core.agent import EnvSpec
from ..tasks import BACKEND_SUITES
from .classic_jax import acrobot, acrobot_obs, cartpole, mountain_car

CLASSIC = {"CartPole-v1": (4, 2, 500), "MountainCar-v0": (2, 3, 200), "Acrobot-v1": (6, 3, 500)}


@dataclass(frozen=True)
class DeviceEnv:
    spec: EnvSpec
    reset: Callable   # key -> observation, environment state
    step: Callable    # state, action, key -> observation, state, reward, terminated, truncated


def make_device_env(env_id, suite, max_episode_steps=None, clip_action=True):
    prefix, _, name = env_id.partition("/")
    if prefix == "EnvPool" or BACKEND_SUITES.get(prefix) != suite:
        raise ValueError(f"{env_id} needs an explicit GPU task ID for suite {suite}: "
                         "JAX/CartPole-v1, Gymnax/Breakout-MinAtar, Brax/hopper, "
                         "Playground/WalkerWalk or JAXtari/pong")
    if max_episode_steps is not None and max_episode_steps < 1:
        raise ValueError("max_episode_steps must be positive")

    if prefix in ("BSuite", "Craftax", "Navix", "Kinetix"):
        from .extra_suites import make_extra_env
        return make_extra_env(env_id, suite, max_episode_steps, clip_action)

    if prefix == "JAX":
        size, actions, default_limit = CLASSIC[name]
        spec = EnvSpec((size,), "discrete", n_actions=actions, time_limit=max_episode_steps or default_limit,
                       suite=suite, env_id=env_id)
        observe = acrobot_obs if name == "Acrobot-v1" else lambda x: x
        transition = {"CartPole-v1": cartpole, "MountainCar-v0": mountain_car, "Acrobot-v1": acrobot}[name]

        def reset(key):
            if name == "MountainCar-v0":
                x = jax.random.uniform(key, (), jnp.float32, minval=-.6, maxval=-.4)
                state = jnp.stack([x, jnp.float32(0)])
            else:
                bound = .1 if name == "Acrobot-v1" else .05
                state = jax.random.uniform(key, (4,), jnp.float32, minval=-bound, maxval=bound)
            return observe(state), state

        def step(state, action, key):
            state, reward, term = transition(state, action)
            state = state.astype(jnp.float32)
            return observe(state), state, reward, term, False
    elif prefix == "Gymnax":
        import gymnax

        if not name.endswith("-MinAtar"):
            raise ValueError("Gymnax/ requires a MinAtar game")
        env, params = gymnax.make(name)
        limit = max_episode_steps or int(params.max_steps_in_episode)
        # step_env combines timeout and termination. Apply the timeout in our loop
        # so the learner receives the final observation and can bootstrap on truncation.
        params = params.replace(max_steps_in_episode=2**31 - 1)
        spec = EnvSpec(tuple(env.observation_space(params).shape), "discrete",
                       n_actions=int(env.action_space(params).n), time_limit=limit,
                       suite=suite, env_id=env_id)
        def reset(key):
            return env.reset_env(key, params)

        def step(state, action, key):
            obs, state, reward, term, _ = env.step_env(key, state, action, params)
            return obs, state, reward, term, False
    elif prefix in ("Brax", "Playground"):
        if prefix == "Brax":
            from brax import envs
            env = envs.get_environment(name)
            default_limit = 1000
        else:
            from mujoco_playground._src import dm_control_suite
            env = dm_control_suite.load(name, config_overrides={"impl": "jax"})
            default_limit = int(dm_control_suite.get_default_config(name).episode_length)
        dim = int(env.action_size)
        def flatten(obs):
            return jnp.concatenate([jnp.ravel(x) for x in jax.tree_util.tree_leaves(obs)])
        def reset(key):
            state = env.reset(key)
            return flatten(state.obs), state
        shape = jax.eval_shape(reset, jax.random.PRNGKey(0))[0].shape
        spec = EnvSpec(shape, "continuous", action_dim=dim, time_limit=max_episode_steps or default_limit,
                       action_low=(-1.,)*dim, action_high=(1.,)*dim, suite=suite, env_id=env_id)

        def step(state, action, key):
            action = jnp.asarray(action, state.reward.dtype)
            state = env.step(state, jnp.clip(action, -1, 1) if clip_action else action)
            return flatten(state.obs), state, state.reward, state.done.astype(bool), False
    else:
        import jaxtari
        from jaxtari.wrappers import AtariWrapper, PixelObsWrapper

        env = PixelObsWrapper(AtariWrapper(jaxtari.make(name), episodic_life=False),
                              do_pixel_resize=True, grayscale=True, clip_reward=False)
        spec = EnvSpec((4, 84, 84), "discrete", n_actions=int(env.action_space().n),
                       time_limit=max_episode_steps, suite=suite, env_id=env_id)
        def reset(key):
            obs, state = env.reset(key)
            return obs.reshape(spec.obs_shape), state
        def step(state, action, key):
            obs, state, reward, term, trunc, _ = env.step(state, action)
            return obs.reshape(spec.obs_shape), state, reward, term, trunc
    return DeviceEnv(spec, reset, step)
