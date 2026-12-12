"""Canonical task identifiers keep GPU runs separate from CPU reference benchmarks."""
BACKEND_SUITES = {
    "BSuite": "bsuite", "Craftax": "craftax", "Navix": "navix", "Kinetix": "kinetix",
    "JAX": "classic", "Gymnax": "minatar", "Brax": "mujoco",
    "Playground": "dmc", "JAXtari": "atari", "EnvPool": "atari",
}

ALIASES = {
    'CartPole-v1': 'JAX/CartPole-v1',
    'Acrobot-v1': 'JAX/Acrobot-v1',
    'MountainCar-v0': 'JAX/MountainCar-v0',
    'MinAtar/Asterix-v1': 'Gymnax/Asterix-MinAtar',
    'MinAtar/Breakout-v1': 'Gymnax/Breakout-MinAtar',
    'MinAtar/Freeway-v1': 'Gymnax/Freeway-MinAtar',
    'MinAtar/Seaquest-v1': 'Gymnax/Seaquest-MinAtar',
    'MinAtar/SpaceInvaders-v1': 'Gymnax/SpaceInvaders-MinAtar',
    'Ant-v4': 'Brax/ant',
    'HalfCheetah-v4': 'Brax/halfcheetah',
    'Hopper-v4': 'Brax/hopper',
    'Humanoid-v4': 'Brax/humanoid',
    'HumanoidStandup-v4': 'Brax/humanoidstandup',
    'InvertedDoublePendulum-v4': 'Brax/inverted_double_pendulum',
    'InvertedPendulum-v4': 'Brax/inverted_pendulum',
    'Pusher-v4': 'Brax/pusher',
    'Reacher-v4': 'Brax/reacher',
    'Walker2d-v4': 'Brax/walker2d',
    'dmc:acrobot-swingup': 'Playground/AcrobotSwingup',
    'dmc:acrobot-swingup_sparse': 'Playground/AcrobotSwingupSparse',
    'dmc:ball_in_cup-catch': 'Playground/BallInCup',
    'dmc:cartpole-balance': 'Playground/CartpoleBalance',
    'dmc:cartpole-balance_sparse': 'Playground/CartpoleBalanceSparse',
    'dmc:cartpole-swingup': 'Playground/CartpoleSwingup',
    'dmc:cartpole-swingup_sparse': 'Playground/CartpoleSwingupSparse',
    'dmc:cheetah-run': 'Playground/CheetahRun',
    'dmc:finger-spin': 'Playground/FingerSpin',
    'dmc:finger-turn_easy': 'Playground/FingerTurnEasy',
    'dmc:finger-turn_hard': 'Playground/FingerTurnHard',
    'dmc:fish-swim': 'Playground/FishSwim',
    'dmc:hopper-hop': 'Playground/HopperHop',
    'dmc:hopper-stand': 'Playground/HopperStand',
    'dmc:humanoid-run': 'Playground/HumanoidRun',
    'dmc:humanoid-stand': 'Playground/HumanoidStand',
    'dmc:humanoid-walk': 'Playground/HumanoidWalk',
    'dmc:pendulum-swingup': 'Playground/PendulumSwingup',
    'dmc:point_mass-easy': 'Playground/PointMass',
    'dmc:reacher-easy': 'Playground/ReacherEasy',
    'dmc:reacher-hard': 'Playground/ReacherHard',
    'dmc:swimmer-swimmer6': 'Playground/SwimmerSwimmer6',
    'dmc:walker-run': 'Playground/WalkerRun',
    'dmc:walker-stand': 'Playground/WalkerStand',
    'dmc:walker-walk': 'Playground/WalkerWalk',
    'AirRaidNoFrameskip-v4': 'JAXtari/airraid',
    'AlienNoFrameskip-v4': 'JAXtari/alien',
    'AmidarNoFrameskip-v4': 'JAXtari/amidar',
    'AssaultNoFrameskip-v4': 'JAXtari/assault',
    'AsterixNoFrameskip-v4': 'JAXtari/asterix',
    'AsteroidsNoFrameskip-v4': 'JAXtari/asteroids',
    'AtlantisNoFrameskip-v4': 'JAXtari/atlantis',
    'BankHeistNoFrameskip-v4': 'JAXtari/bankheist',
    'BeamRiderNoFrameskip-v4': 'JAXtari/beamrider',
    'BerzerkNoFrameskip-v4': 'JAXtari/berzerk',
    'BoxingNoFrameskip-v4': 'JAXtari/boxing',
    'BreakoutNoFrameskip-v4': 'JAXtari/breakout',
    'CentipedeNoFrameskip-v4': 'JAXtari/centipede',
    'ChopperCommandNoFrameskip-v4': 'JAXtari/choppercommand',
    'EnduroNoFrameskip-v4': 'JAXtari/enduro',
    'FishingDerbyNoFrameskip-v4': 'JAXtari/fishingderby',
    'FreewayNoFrameskip-v4': 'JAXtari/freeway',
    'FrostbiteNoFrameskip-v4': 'JAXtari/frostbite',
    'GopherNoFrameskip-v4': 'JAXtari/gopher',
    'GravitarNoFrameskip-v4': 'JAXtari/gravitar',
    'KangarooNoFrameskip-v4': 'JAXtari/kangaroo',
    'MontezumaRevengeNoFrameskip-v4': 'JAXtari/montezumarevenge',
    'MsPacmanNoFrameskip-v4': 'JAXtari/mspacman',
    'NameThisGameNoFrameskip-v4': 'JAXtari/namethisgame',
    'PhoenixNoFrameskip-v4': 'JAXtari/phoenix',
    'PongNoFrameskip-v4': 'JAXtari/pong',
    'QbertNoFrameskip-v4': 'JAXtari/qbert',
    'RiverraidNoFrameskip-v4': 'JAXtari/riverraid',
    'RoadRunnerNoFrameskip-v4': 'JAXtari/roadrunner',
    'SeaquestNoFrameskip-v4': 'JAXtari/seaquest',
    'SkiingNoFrameskip-v4': 'JAXtari/skiing',
    'SpaceInvadersNoFrameskip-v4': 'JAXtari/spaceinvaders',
    'TennisNoFrameskip-v4': 'JAXtari/tennis',
    'TimePilotNoFrameskip-v4': 'JAXtari/timepilot',
    'UpNDownNoFrameskip-v4': 'JAXtari/upndown',
    'VentureNoFrameskip-v4': 'JAXtari/venture',
    'VideoPinballNoFrameskip-v4': 'JAXtari/videopinball',
    'WizardOfWorNoFrameskip-v4': 'JAXtari/wizardofwor',
    'YarsRevengeNoFrameskip-v4': 'JAXtari/yarsrevenge',
}
SOURCES = {v: k for k, v in ALIASES.items()}


def canonical_id(env_id):
    if env_id in ALIASES:
        return ALIASES[env_id]
    prefix, separator, name = env_id.partition("/")
    if prefix in BACKEND_SUITES and separator and name:
        return env_id
    raise ValueError(f"No GPU environment registered for {env_id!r}. Choose an ID from configs/suites/gpu_*.yaml.")


def source_id(env_id):
    if env_id.startswith("EnvPool/") and env_id.endswith("-v5"):
        return env_id.split("/")[1][:-3] + "NoFrameskip-v4"
    return SOURCES.get(env_id, env_id)
