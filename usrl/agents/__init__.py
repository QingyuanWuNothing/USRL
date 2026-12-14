"""Methods.  Importing this package registers every agent.

q.py                stream_q, stream_c51        action values, discrete actions
actor_critic.py     stream_ac                   state-value critic, likelihood-ratio actor
optimistic_sarsa.py optimistic_sarsa        q plus a traced uncertainty-value head (new, unvalidated; diagnostic)
directed_sarsa.py   directed_sarsa          SARSA whose exploratory actions follow an uncertainty value (new, unvalidated)
q_actor_critic.py   stream_rac, avg, s2ac       action-value critic, reparameterized actor
gradient_td.py      stream_qrc, stream_arc      critics with a gradient-TD correction
baselines.py        dqn, sac, ppo, random       reference agents outside the framework
"""

from ..core.agent import Agent, EnvSpec, available_agents, make_agent, register_agent  # noqa: F401
from . import actor_critic, baselines, directed_sarsa, gradient_td, optimistic_sarsa, q, q_actor_critic  # noqa: F401  (registration)
