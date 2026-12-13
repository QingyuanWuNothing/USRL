"""JIT-compiled interaction blocks with independent learners and per-seed random keys."""
import jax
import jax.numpy as jnp

from .envs.envpool_atari import EnvPoolAtari


def kernels(agent, env, variants=None):
    """``variants = (build, table)`` makes hyperparameters inputs of the compiled program:
    ``table[lane]`` holds that lane's values and ``build(row)`` returns its agent.  The
    agents must differ only in those values (``agent`` supplies everything structural)."""
    hybrid = isinstance(env, EnvPoolAtari)
    build, table = variants or ((lambda row: agent), None)

    values = [table]   # the per-lane values in use: an input of the compiled functions below

    def rows(lanes):   # one row of hyperparameters per lane (empty rows without variants)
        return jnp.zeros((lanes, 0)) if table is None else values[0]

    def initialize_lane(seed, initial_obs, row):
        agent = build(row)
        learner, run_key, first_key = jax.random.split(jax.random.PRNGKey(seed), 3)
        env_key, reset_key = jax.random.split(jax.random.fold_in(run_key, 0))
        if hybrid:
            raw, simulator = initial_obs, jnp.int32(0)
        else:
            raw, simulator = env.reset(reset_key)
        state, obs = agent.reset_obs(agent.init(learner), raw)
        state, action = agent.act(state, obs, jax.random.fold_in(first_key, 0))
        return state, simulator, obs, action, env_key, run_key, jnp.int32(0), jnp.float32(0)

    init_batch = jax.jit(jax.vmap(initialize_lane))

    def initialize(seeds):
        initial = env.initial() if hybrid else jnp.zeros(seeds.shape)
        return init_batch(seeds, initial, rows(seeds.shape[0]))

    def safe(action):
        invalid = ~jnp.all(jnp.isfinite(action))
        if env.spec.action_kind == "discrete":
            invalid |= (action < 0) | (action >= env.spec.n_actions)
        return jnp.where(invalid, jnp.zeros_like(action), action), invalid

    def learn(state, obs, action, raw, reward, term, trunc, run_key, row, t):
        agent = build(row)
        key = jax.random.fold_in(run_key, t)
        update_key, first_key = jax.random.split(key)
        state, new_obs, scaled = agent.observe(state, raw, reward, term, trunc)
        state, action, info = agent.update(state, obs, action, scaled, new_obs, term, trunc,
                                           jnp.where(term | trunc, update_key, key))
        return state, new_obs, action, info, first_key

    def reset_lane(carry, done, keys, provided, row):
        agent = build(row)
        state, simulator, obs, action, *rest = carry
        def reset(_):
            raw, sim = (provided, simulator) if hybrid else env.reset(keys[0])
            st, first_obs = agent.reset_obs(state, raw)
            first_action = action
            if not agent.carry_action_across_reset:
                st, first_action = agent.act(st, first_obs, keys[1])
            return st, sim, first_obs, first_action
        first = jax.lax.cond(done, reset, lambda _: (state, simulator, obs, action), None)
        return (*first, *rest)

    def step(carry, t):
        state, simulator, obs, action, env_key, run_key, age, score = carry
        safe_action, invalid = jax.vmap(safe)(action)
        split_keys = jax.vmap(lambda k: jax.random.split(k, 3))(env_key)
        env_key, step_keys, reset_keys = (split_keys[:,i] for i in range(3))
        if hybrid:
            raw, reward, term, trunc = env.step_batch(safe_action)
        else:
            raw, simulator, reward, term, trunc = jax.vmap(env.step)(simulator, safe_action, step_keys)
        age = age + 1
        if env.spec.time_limit is not None:
            trunc = trunc | (age >= env.spec.time_limit)
        done = term | trunc
        state, obs, action, info, first_keys = jax.vmap(learn, in_axes=(0,0,0,0,0,0,0,0,0,None))(
            state, obs, action, raw, reward, term, trunc, run_key, rows(run_key.shape[0]), t)
        score = score + reward.astype(jnp.float32)
        carry = (state, simulator, obs, action, env_key, run_key, jnp.where(done, 0, age),
                 jnp.where(done, 0., score))

        def reset_batch(c):
            provided = env.reset_done(done) if hybrid else done
            return jax.vmap(reset_lane)(c, done, (reset_keys, first_keys), provided, rows(done.shape[0]))

        carry = jax.lax.cond(jnp.any(done), reset_batch, lambda c: c, carry)
        return carry, (done, score, age, invalid, info)

    def block(carry, start, length):
        carry, (done, scores, ages, invalid, info) = jax.lax.scan(
            step, carry, start + jnp.arange(1, length+1, dtype=jnp.int32))
        sums = jax.tree_util.tree_map(lambda x: x.astype(jnp.float32).sum(axis=0), info)
        return carry, (done, scores, ages, invalid), sums

    def finite(state):
        leaves = [x for x in jax.tree_util.tree_leaves(state) if jnp.issubdtype(x.dtype, jnp.floating)]
        return jnp.all(jnp.stack([jnp.isfinite(x).all() for x in leaves])) if leaves else jnp.array(True)

    if table is None:
        return initialize, jax.jit(block, static_argnums=(2,)), jax.jit(jax.vmap(finite))

    def block_with(carry, start, length, lane_values):
        # The values are an argument, not a constant of the program, so configurations
        # that differ only in them compile to the same program (and share its cache entry).
        values[0] = lane_values
        try:
            return block(carry, start, length)
        finally:
            values[0] = table

    compiled = jax.jit(block_with, static_argnums=(2,))
    return initialize, lambda carry, start, length: compiled(carry, start, length, table), jax.jit(jax.vmap(finite))
