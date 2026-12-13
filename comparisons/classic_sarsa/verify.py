"""Check reset streams and device one-step dynamics against Gymnasium."""
import gymnasium as gym
import jax
import numpy as np

from dynamics import acrobot, acrobot_obs, mountain_car, reset_states

for task in ("MountainCar-v0", "Acrobot-v1"):
    env = gym.make(task, max_episode_steps=1000)
    robot = task == "Acrobot-v1"
    obs = acrobot_obs if robot else lambda x: x
    step = jax.jit(acrobot if robot else mountain_car)
    rng = np.random.default_rng(123)
    starts = reset_states(task, 123, 100)
    for i in range(100):
        initial, _ = env.reset(seed=123 if i == 0 else None)
        np.testing.assert_allclose(obs(starts[i]), initial, atol=2e-7)
    low = [-np.pi, -np.pi, -4*np.pi, -9*np.pi] if robot else [-1.2, -.07]
    high = -np.array(low) if robot else [.6, .07]
    error = 0.
    for i in range(1000):
        state = rng.uniform(low, high).astype(np.float32)
        action = rng.integers(3)
        age = 999 if i%2 else 0
        env.unwrapped.state = state.copy()
        env._elapsed_steps = age
        target, reward, term, trunc, _ = env.step(action)
        raw, r, t, u = step(state, action, age)
        error = max(error,float(np.max(np.abs(obs(raw)-target))))
        assert (r,t,u)==(reward,term,trunc)
    assert error < (1e-3 if robot else 1e-6)
    print(task, error, flush=True)
