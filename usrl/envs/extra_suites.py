"""Device-resident symbolic observation tasks used with USRL's MLP presets."""
import jax
import jax.numpy as jnp

from ..core.agent import EnvSpec
from .device import DeviceEnv


def make_extra_env(env_id, suite, max_episode_steps, clip_action):
    _, name = env_id.split("/", 1)
    if suite == "kinetix":
        return _kinetix(env_id, name, max_episode_steps, clip_action)

    if suite == "navix":
        import navix

        if name != "Navix-DoorKey-5x5-v0":
            raise ValueError(f"Unknown Navix task: {name}")
        env = navix.make(name, disable_autoreset=True)
        horizon, actions = env.max_steps, len(env.action_set)

        def reset(key):
            ts = env.reset(key)
            return ts.observation.ravel(), ts

        def step(state, action, key):
            ts = env.step(state, action)
            return ts.observation.ravel(), ts, ts.reward, ts.is_termination(), ts.is_truncation()
    else:
        if suite == "bsuite":
            import gymnax

            if name not in ("Catch-bsuite", "DeepSea-bsuite", "DiscountingChain-bsuite"):
                raise ValueError(f"Unknown bsuite task: {name}")
            env, params = gymnax.make(name)
            horizon = params.max_steps_in_episode
        else:
            from craftax.craftax_env import make_craftax_env_from_name

            if name != "Craftax-Classic-Symbolic-v1":
                raise ValueError(f"Unknown Craftax task: {name}")
            env = make_craftax_env_from_name(name, auto_reset=False)
            params = env.default_params
            horizon = params.max_timesteps
            params = params.replace(max_timesteps=2**31 - 1)
        actions = int(env.action_space(params).n)

        def reset(key):
            obs, state = env.reset_env(key, params)
            return obs.ravel(), state

        def step(state, action, key):
            obs, state, reward, term, _ = env.step_env(key, state, action, params)
            return obs.ravel(), state, reward, term, False

    shape = jax.eval_shape(reset, jax.random.PRNGKey(0))[0].shape
    spec = EnvSpec(shape, "discrete", n_actions=actions, time_limit=min(max_episode_steps or horizon, horizon),
                   suite=suite, env_id=env_id)
    return DeviceEnv(spec, reset, step)


def _kinetix(env_id, name, max_episode_steps, clip_action):
    from kinetix.environment.env import make_kinetix_env
    from kinetix.environment.spaces import ActionType, ObservationType
    from kinetix.util.saving import load_from_json_file

    if name not in ("s/h0_weak_thrust", "s/h2_one_wheel_car", "s/h1_thrust_over_ball"):
        raise ValueError(f"Unknown Kinetix level: {name}")
    level, static, params = load_from_json_file(name)
    horizon = int(params.max_timesteps)
    params = params.replace(max_timesteps=2**31 - 1)
    env = make_kinetix_env(ActionType.CONTINUOUS, ObservationType.SYMBOLIC_FLAT, None,
                           params, static, auto_reset=False)
    dim, = env.action_space(params).shape

    def reset(key):
        return env.reset_env(key, params, level)

    def step(state, action, key):
        if clip_action:
            action = jnp.clip(action, -1., 1.)
        obs, state, reward, term, _ = env.step_env(key, state, action, params)
        return obs, state, reward, term, False

    shape = jax.eval_shape(reset, jax.random.PRNGKey(0))[0].shape
    spec = EnvSpec(shape, "continuous", action_dim=dim, action_low=(-1.,) * dim, action_high=(1.,) * dim,
                   time_limit=min(max_episode_steps or horizon, horizon), suite="kinetix", env_id=env_id)
    return DeviceEnv(spec, reset, step)
