"""Controllers by name. Each is a `policy(obs, env) -> action dict` for CoolingEnv.

  plantmpc[@s<N>|@linear][:limit=38.5,w=200,preview=cdu90]   T-MPC (tmpc/control/plant_mpc.py); @s<N>: plant models of seed N;
                                                             @linear: the classical MPC with ridge models
  pid_tp[:set=38,kp=4]                                       PID on the tower offset and the pumps
  bangbang_tp[:on=39,off=38,tower_on=-2]                     bang-bang on the same
  fixed[:dp=38,tower=-2]                                     fixed setting (max cooling; dp=25,tower=4: min energy)
  ppo@<run>/seed<N>                                          LC-Opt's PPO (models/ppo/)
  delay:obs=60,cdu=0,tower=60/<any of the above>             the same with late measurements or actions, in seconds
The paper's settings are in PAPER.
"""

PAPER = {
    'T-MPC': 'plantmpc:limit=38.5,w=200,preview=cdu90',
    'Classical MPC': 'plantmpc@linear:limit=38.5,w=200,preview=cdu90',
    'PID': 'pid_tp:set=38,kp=4',
    'Bang-bang': 'bangbang_tp:on=39,off=38,tower_on=-2',
    'PPO (LC-Opt)': 'ppo@mlp_lcopt-cooling_env-lcopt-trainsel/seed1',
    'Max cooling': 'fixed:dp=38,tower=-2',
    'Min energy': 'fixed:dp=25,tower=4',
}


def make_controller(name):
    """A controller by its name above, or by its name in the paper (a key of PAPER)."""
    name = PAPER.get(name, name)
    kind = name.split(':')[0].split('@')[0]
    if kind == 'delay':
        from tmpc.control.timing import make_delayed
        return make_delayed(name, make_controller)
    if kind == 'plantmpc':
        from tmpc.control.plant_mpc import make_plant_mpc
        return make_plant_mpc(name)
    if kind == 'ppo' or '/seed' in name:                     # results/daily/rl_*.csv have the run names without 'ppo@'
        from tmpc.training.ppo import load_cooling_env_policy
        return load_cooling_env_policy(name.removeprefix('ppo@'))
    from tmpc.control.classic import BangBangTowerPump, Fixed, PIDTowerPump
    classes = {'pid_tp': PIDTowerPump, 'bangbang_tp': BangBangTowerPump, 'fixed': Fixed}
    if kind not in classes:
        raise ValueError(f'unknown controller {name!r}')
    options = name.partition(':')[2]
    return classes[kind](**{k: float(v) for k, v in (kv.split('=') for kv in options.split(',') if kv)})
