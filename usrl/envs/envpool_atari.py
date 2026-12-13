"""Synchronous ALE reference environments. JAX invokes one ordered CPU callback per batch."""
import jax
import numpy as np

from ..core.agent import EnvSpec


class EnvPoolAtari:
    def __init__(self, env_id, seeds, max_episode_steps=None, num_workers=0):
        import envpool

        self.name = env_id
        self.seeds = seeds
        self.limit = max_episode_steps or 27000
        self.pool = envpool.make_gymnasium(
            env_id.split("/", 1)[1], num_envs=len(seeds), batch_size=len(seeds),
            env_seed=list(seeds), num_threads=num_workers or len(seeds),
            max_episode_steps=self.limit, frame_skip=4, stack_num=4, gray_scale=True,
            img_height=84, img_width=84, reward_clip=False, repeat_action_probability=0.,
            episodic_life=False, use_fire_reset=True, noop_max=30, use_inter_area_resize=True)
        space = self.pool.observation_space
        self.spec = EnvSpec(space.shape, "discrete", n_actions=int(self.pool.action_space.n),
                            time_limit=self.limit, suite="atari", env_id=env_id)
        self.obs_type = jax.ShapeDtypeStruct((len(seeds), *space.shape), space.dtype)
        self.history = bytearray()
        self.record_actions = False

    def initial(self):
        obs, info = self.pool.reset()
        return obs[np.argsort(info["env_id"])]

    def _advance(self, actions):
        actions = np.asarray(actions, dtype=np.int32)
        obs, reward, term, trunc, info = self.pool.step(actions)
        order = np.argsort(info["env_id"])
        return obs[order], reward[order], term[order], trunc[order]

    def _step(self, actions):
        result = self._advance(actions)
        if self.record_actions:
            self.history.extend(np.asarray(actions, dtype=np.uint8).tobytes())
        return result

    def _reset_done(self, done):
        ids = np.flatnonzero(done).astype(np.int32)
        obs, info = self.pool.reset(ids)
        result = np.zeros(self.obs_type.shape, dtype=self.obs_type.dtype)
        result[info["env_id"]] = obs
        return result

    def step_batch(self, actions):
        from jax.experimental import io_callback
        count = len(self.seeds)
        flag = jax.ShapeDtypeStruct((count,), np.bool_)
        types = (self.obs_type, jax.ShapeDtypeStruct((count,), np.float32), flag, flag)
        return io_callback(self._step, types, actions, ordered=True)

    def reset_done(self, done):
        from jax.experimental import io_callback
        return io_callback(self._reset_done, self.obs_type, done, ordered=True)

    def restore(self, history, steps):
        # EnvPool has no portable ALE pool snapshot. Rebuild its exact state from
        # the original seeds and recorded actions before resuming the GPU learner.
        if len(history) != steps * len(self.seeds):
            raise ValueError("EnvPool checkpoint has an incomplete action history")
        self.initial()
        for actions in np.frombuffer(history, np.uint8).reshape(steps, len(self.seeds)):
            _, _, term, trunc = self._advance(actions)
            done = term | trunc
            if done.any():
                self._reset_done(done)
        self.history = bytearray(history)
