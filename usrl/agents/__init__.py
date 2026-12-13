"""Methods.  Importing this package registers every agent.

q.py                stream_q, stream_c51        action values, discrete actions
actor_critic.py     stream_ac                   state-value critic, likelihood-ratio actor
q_actor_critic.py   stream_rac, avg, s2ac       action-value critic, reparameterized actor
gradient_td.py      stream_qrc, stream_arc      critics with a gradient-TD correction
bounded_link.py     stream_q_c51aux, shift_c51  C51 auxiliary head; shift-trace C51(λ)  [new, unvalidated]
baselines.py        dqn, sac, ppo, random       reference agents outside the framework
"""

from ..core.agent import Agent, EnvSpec, available_agents, make_agent, register_agent  # noqa: F401
from . import actor_critic, baselines, bounded_link, gradient_td, q, q_actor_critic  # noqa: F401  (registration)
