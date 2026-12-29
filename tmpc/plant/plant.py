"""Python plant: the equations of LC-Opt's reduced Frontier model (an FMU) on a fixed step, behind the FMU's own interface
(get/set by FMU variable name, do_step, reset, get_fmu_state/set_fmu_state). It runs for days without the FMU solver's
"step size too small" failure.

Structure (all of it read from the compiled FMU):
- 5 compute blocks: CDU (2 pumps, ITD heat exchanger with a UA table, facility valve), 3 identical racks of which one
  is simulated (flow and heat x3), 3 blade-group branches per rack, 7 rack volumes, PIDs on supply temperature
  (valve) and rack Δp (pump speed).
- Facility loop: 4 pump trains (2 staged on), 3 large volumes, 4 economizer heat exchangers (3 on + 1 at 1 % opening),
  the datacenter bypass (PID on a 189 kg/s minimum flow), 150 m³ plenums.
- Tower loop: 1 pump at its minimum speed, 4 heat-exchanger branches, 2 YorkCalc cells with fan PIs on the tower
  setpoint.

n_cdu (Python plant only; the FMU's 5 are compiled in): N compute blocks on one shared facility loop sized to the IT
load. The facility and tower loops are scaled by k = N / 5 as k identical copies of the FMU's in parallel, mixed in
the same volumes: every facility/tower flow, volume, pump power, economizer UA, tower cell and fan power x k, the
pressures (Δp) and controllers unchanged. So N = 5 is the FMU's plant, and N = 10 with CDUs 6-10 = copies of 1-5 gives
the same temperatures as N = 5. Extra CDUs start from the FMU's state of CDU (c mod 5).

Numerics: temperatures by backward Euler (linear in T for given flows, unconditionally stable); hydraulics are linear
networks around the pumps, solved every substep by a few Newton iterations warm-started from the last solution;
controllers and filters discretized exactly. Pressures exist only as differences (no expansion tanks)."""
import copy
import json
import re
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .components import (CP, CDUP_CURVE, HTWP_CURVE, CTWP_CURVE, PID, Filter, TowerCell, density)

N_CB, N_EHX, N_PT, N_CELL = 5, 4, 4, 2
PSI = 6894.757
DATA = Path(__file__).with_name('fmu_data.json')

# ---------------------------------------------------------------- hydraulic coefficients (identified from the FMU)
R_DP_RACK = 16500.0          # rack dp_inlet and dp_outlet, each
R_BRANCH, K_BRANCH = 165.0, 7.5e-5   # resistor1/2/3 (+resistor6 on branch 3); valveLinear: m = k op dp
R_HEX_SEC, R_HEX_PRI = 5 * 636.745, 5 * 1600.0
R_CDU_IO, K_CV, R_CDU_DP = 0.0909091, 0.00022, 2000.0   # dP_HTWS and dP_HTWR are resistances, each
K_BYPASS, R_BYPASS_PIPE = 0.00173859, 1344.7
R_DC_IO, R_CEP_IO, R_E102 = 0.00834228, 0.00333333, 110.316
K_PT_HTW = 0.15
R_TO_EHX, K_EHX_A, R_EHX_1 = 1.33333, 1.0, 5 * 19.5734
K_EHX_B, R_EHX_2 = 1.25, 5 * 29.0599
K_PT_CTW, R_CTW_LIN = 0.5, 50.0 + 2e-5 + 2e-5 + 50.0 + 0.01 + 0.01 + 0.2
K_CELL_VALVE, K_PREDRO = 1.0, 0.38895929764842885
UA_EHX, CF_EHX = 4036781.855907237, 1.2331517311882159
M_MIN_DC = 3000 * 0.063      # bypass keeps the datacenter flow at >= 189 kg/s
P_SEC, P_FAC, P_CTW = -0.9e6, 0.5e6, 0.28e6   # typical absolute pressures, only for densities
CT_PUMP_NREL = 45.0          # tower pump PID sits at its minimum (pressure above setpoint in every FMU run)
HTWP_N_ON, EHX_OPEN = 2, np.array([1.0, 1.0, 1.0, 0.01])   # staging seen in every FMU run (see notes)
SPARSE_ABOVE = 10            # n_cdu above this: sparse solve (same equations; the validated N <= 10 runs stay dense)

# ---------------------------------------------------------------- volumes: (name, V m3 or mass kg, loop pressure)
# n_racks: racks simulated per CDU. 1 (the FMU's structure): one rack stands for 3 identical racks (flow and heat x3).
# 3: each of the 3 racks has its own volumes, load and valves (Python plant only; the extra racks are cabinet[2], [3]).
def _rk(r):
    """Name prefix of rack r's volumes and flows (rack 0 keeps the FMU-structure names)."""
    return '' if r == 0 else f'r{r}.'


def _volumes(n_racks=1, n_cdu=N_CB):
    v = []
    for c in range(n_cdu):
        b = f'cb{c}.'
        v += [(b + f'hs{i}', 0.0102, P_SEC) for i in range(1, 6)]
        v += [(b + 'ctee', 0.001, P_SEC), (b + 'pic', 0.01, P_SEC)]
        for r in range(n_racks):
            q = b + _rk(r)
            v += [(q + 'tee', 0.05, P_SEC), (q + 'tee1', 0.05, P_SEC), (q + 'cc1', 0.02736, P_SEC),
                  (q + 'cc2', 0.02736, P_SEC), (q + 'cc3', 0.02819, P_SEC), (q + 'tee2', 0.05, P_SEC),
                  (q + 'tee3', 0.05, P_SEC)]
        v += [(b + 'poc', 0.01, P_SEC)]
        v += [(b + 'picdu', 0.01, P_FAC)] + [(b + f'hp{i}', 0.0102, P_FAC) for i in range(1, 6)] + [(b + 'pocdu', 0.01, P_FAC)]
    v += [('dc_in', 6.5, P_FAC), ('dc_out', 6.5, P_FAC), ('pid_in', 150.0, P_FAC), ('pid_out', 150.0, P_FAC),
          ('pii', 1.0, P_FAC), ('poi', 1.0, P_FAC), ('htwr1', 100.0, P_FAC), ('htwr2', 25.0, P_FAC), ('htws', 100.0, P_FAC)]
    v += [(f'pt{i}', 0.01, P_FAC) for i in range(N_PT)]
    v += [(f'e1_{j}_{i}', 0.02, P_FAC) for j in range(N_EHX) for i in range(1, 6)]
    v += [(f'e2_{j}_{i}', 0.02, P_CTW) for j in range(N_EHX) for i in range(1, 6)]
    v += [('pi_a2', 0.01, P_CTW), ('po_b2', 0.01, P_CTW), ('pictl', 10.0, P_CTW), ('poctl', 10.0, P_CTW),
          ('ctwr', 50.0, P_CTW), ('twr_in', 1.0, P_CTW), ('twr_out', 1.0, P_CTW), ('ctl_out', 1.0, P_CTW),
          ('ctws1', 50.0, P_CTW), ('ptc', 0.01, P_CTW), ('ctws2', 10.0, P_CTW)]
    v += [(f'pcell{i}', 0.01, P_CTW) for i in range(N_CELL)] + [(f'ctvol{i}', 2.3164, P_CTW) for i in range(N_CELL)]
    return v


def _edges(n_racks=1, n_cdu=N_CB):
    """(source volume, destination volume, flow name, multiplier): the destination receives flow * multiplier from the
    source at the source's temperature."""
    e = []
    for c in range(n_cdu):
        b = f'cb{c}.'
        e += [(b + 'poc', b + 'hs1', f'sec{c}', 1)] + [(b + f'hs{i}', b + f'hs{i + 1}', f'sec{c}', 1) for i in range(1, 5)]
        e += [(b + 'hs5', b + 'ctee', f'sec{c}', 1), (b + 'ctee', b + 'pic', f'sec{c}', 1)]
        for r in range(n_racks):
            q, f = b + _rk(r), f'br{c}{_rk(r)}'
            rack_in = (f'sec{c}', 1 / 3) if n_racks == 1 else (f'rack{c}_{r}', 1)    # one of the 3 identical racks
            rack_out = f'sec{c}' if n_racks == 1 else f'rack{c}_{r}'                # 1 rack: its return = the CDU flow
            e += [(b + 'pic', q + 'tee', *rack_in),
                  (q + 'tee', q + 'cc1', f + '_0', 1), (q + 'tee', q + 'tee1', f + '_12', 1),
                  (q + 'tee1', q + 'cc2', f + '_1', 1), (q + 'tee1', q + 'cc3', f + '_2', 1),
                  (q + 'cc1', q + 'tee2', f + '_0', 1), (q + 'cc2', q + 'tee2', f + '_1', 1),
                  (q + 'tee2', q + 'tee3', f + '_01', 1), (q + 'cc3', q + 'tee3', f + '_2', 1),
                  (q + 'tee3', b + 'poc', rack_out, 1)]
        e += [('dc_in', b + 'picdu', f'pri{c}', 1), (b + 'picdu', b + 'hp1', f'pri{c}', 1)]
        e += [(b + f'hp{i}', b + f'hp{i + 1}', f'pri{c}', 1) for i in range(1, 5)]
        e += [(b + 'hp5', b + 'pocdu', f'pri{c}', 1), (b + 'pocdu', 'dc_out', f'pri{c}', 1)]
    e += [('dc_in', 'dc_out', 'byp', 1), ('dc_out', 'pid_out', 'fac', 1), ('pid_out', 'pii', 'fac', 1),
          ('pii', 'htwr1', 'fac', 1), ('htws', 'poi', 'fac', 1), ('poi', 'pid_in', 'fac', 1), ('pid_in', 'dc_in', 'fac', 1)]
    e += [('htwr1', f'pt{i}', f'pt{i}', 1) for i in range(N_PT)] + [(f'pt{i}', 'htwr2', f'pt{i}', 1) for i in range(N_PT)]
    for j in range(N_EHX):
        e += [('htwr2', f'e1_{j}_1', f'e1_{j}', 1)] + [(f'e1_{j}_{i}', f'e1_{j}_{i + 1}', f'e1_{j}', 1) for i in range(1, 5)]
        e += [(f'e1_{j}_5', 'htws', f'e1_{j}', 1)]
        e += [('pi_a2', f'e2_{j}_1', f'e2_{j}', 1)] + [(f'e2_{j}_{i}', f'e2_{j}_{i + 1}', f'e2_{j}', 1) for i in range(1, 5)]
        e += [(f'e2_{j}_5', 'po_b2', f'e2_{j}', 1)]
    e += [('ctws2', 'poctl', 'ct', 1), ('poctl', 'pi_a2', 'ct', 1), ('po_b2', 'pictl', 'ct', 1), ('pictl', 'ctwr', 'ct', 1),
          ('ctwr', 'twr_in', 'ct', 1), ('twr_out', 'ctl_out', 'ct', 1), ('ctl_out', 'ctws1', 'ct', 1),
          ('ctws1', 'ptc', 'ct', 1), ('ptc', 'ctws2', 'ct', 1)]
    for i in range(N_CELL):
        e += [('twr_in', f'pcell{i}', f'cell{i}', 1), (f'pcell{i}', f'ctvol{i}', f'cell{i}', 1),
              (f'ctvol{i}', 'twr_out', f'cell{i}', 1)]
    return e


def _per_cdu(name):
    """True for a compute-block volume (cb<c>.*) or flow (sec<c>, pri<c>, br<c>*, rack<c>_<r>)."""
    return re.match(r'(cb|sec|pri|br|rack)\d', name) is not None


class Topology:
    """Volumes, flow edges and the index arrays the plant uses, for n_racks racks per CDU and n_cdu CDUs (the facility
    scaled by k = n_cdu / 5: its volumes' masses and flows x k)."""

    def __init__(self, n_racks=1, n_cdu=N_CB):
        self.n_racks, self.n_cdu, self.k = n_racks, n_cdu, n_cdu / N_CB
        self.VOLS = _volumes(n_racks, n_cdu)
        self.IDX = IDX = {n: i for i, (n, _, _) in enumerate(self.VOLS)}
        self.MASS = np.array([V * density(305.0, p) * (1 if _per_cdu(n) else self.k) for n, V, p in self.VOLS])
        self.EDGES = _edges(n_racks, n_cdu)
        self.FLOWS = sorted({f for _, _, f, _ in self.EDGES})
        self.FIDX = {f: i for i, f in enumerate(self.FLOWS)}
        self.E_SRC = np.array([IDX[s] for s, _, _, _ in self.EDGES])
        self.E_DST = np.array([IDX[d] for _, d, _, _ in self.EDGES])
        self.E_FLOW = np.array([self.FIDX[f] for _, _, f, _ in self.EDGES])
        self.E_MULT = np.array([m * (1 if _per_cdu(f) else self.k) for _, _, f, m in self.EDGES], float)
        # economizer heat-exchanger pairs, counter-current: side-1 node i with side-2 node 6 - i
        self.EHX_A = np.array([IDX[f'e1_{j}_{i}'] for j in range(N_EHX) for i in range(1, 6)])
        self.EHX_B = np.array([IDX[f'e2_{j}_{6 - i}'] for j in range(N_EHX) for i in range(1, 6)])
        self.HS = np.array([[IDX[f'cb{c}.hs{i}'] for i in range(1, 6)] for c in range(n_cdu)])
        self.HP = np.array([[IDX[f'cb{c}.hp{i}'] for i in range(1, 6)] for c in range(n_cdu)])
        self.POC = np.array([IDX[f'cb{c}.poc'] for c in range(n_cdu)])
        self.PICDU = np.array([IDX[f'cb{c}.picdu'] for c in range(n_cdu)])
        self.PIC = np.array([IDX[f'cb{c}.pic'] for c in range(n_cdu)])
        self.CC = np.array([[[IDX[f'cb{c}.{_rk(r)}cc{k}'] for k in range(1, 4)] for r in range(n_racks)]
                            for c in range(n_cdu)])                              # (CDU, rack, blade group)
        self.PCELL = np.array([IDX[f'pcell{i}'] for i in range(N_CELL)])
        self.CTVOL = np.array([IDX[f'ctvol{i}'] for i in range(N_CELL)])
        self.INPUTS = _input_names(n_racks, n_cdu)


VOLS = _volumes()        # the FMU's structure (initial state and validation names)


# FMU names of the volumes (initial state from the FMU's hot start, and validation)
def fmu_volume_name(n):
    """FMU name of a volume; the extra racks' volumes (n_racks=3) map to the simulated rack's."""
    n = re.sub(r'\.r\d\.', '.', n)
    m = re.match(r'cb(\d+)\.(.*)', n)
    if m:
        c, k = int(m.group(1)) + 1, m.group(2)
        b = f'simulator[1].datacenter[1].computeBlock[{c}].'
        cab = {'tee': 'tee', 'tee1': 'tee1', 'tee2': 'tee2', 'tee3': 'tee3', 'cc1': 'coolingChannels_1',
               'cc2': 'coolingChannels_2', 'cc3': 'coolingChannels_3'}
        if k in cab:
            return b + f'cabinet[1].{cab[k]}.medium.T'
        if k.startswith('hs') or k.startswith('hp'):
            return b + f'cdu[1].HEX.CDU_HEX.volume_{1 if k[1] == "s" else 2}[{k[2]}].medium.T'
        return b + {'ctee': 'cdu[1].tee', 'pic': 'plenum_inlet_cabinet', 'poc': 'plenum_outlet_cabinet',
                    'picdu': 'plenum_inlet_cdu', 'pocdu': 'plenum_outlet_cdu'}[k] + '.medium.T'
    cep, htw, ctl = ('simulator[1].centralEnergyPlant[1].', 'simulator[1].centralEnergyPlant[1].hotWaterLoop[1].',
                     'simulator[1].centralEnergyPlant[1].coolingTowerLoop[1].')
    m = re.match(r'e([12])_(\d)_(\d)', n)
    if m:
        return htw + f'EHX1[{int(m.group(2)) + 1}].HTWP_EHX_HEX.volume_{m.group(1)}[{m.group(3)}].medium.T'
    m = re.match(r'(pt|pcell|ctvol)(\d)', n)
    if m:
        i = int(m.group(2)) + 1
        return {'pt': htw + f'pumpTrain[{i}].volume.medium.T', 'pcell': ctl + f'coolingTower[1].plenum_cell[{i}].medium.T',
                'ctvol': ctl + f'coolingTower[1].cell[{i}].CT.vol.T'}[m.group(1)]
    return {'dc_in': 'simulator[1].datacenter[1].plenum_inlet.medium.T', 'dc_out': 'simulator[1].datacenter[1].plenum_outlet.medium.T',
            'pid_in': 'simulator[1].plenum_inlet_datacenter.medium.T', 'pid_out': 'simulator[1].plenum_outlet_datacenter.medium.T',
            'pii': cep + 'plenum_inlet_intermediateLoop.medium.T', 'poi': cep + 'plenum_outlet_intermediateLoop.medium.T',
            'htwr1': htw + 'volHTWR1.medium.T', 'htwr2': htw + 'volHTWR2.medium.T', 'htws': htw + 'volHTWS.medium.T',
            'pi_a2': htw + 'plenum_inlet_a2.medium.T', 'po_b2': htw + 'plenum_outlet_b2.medium.T',
            'pictl': cep + 'plenum_inlet_coolingTowerLoop.medium.T', 'poctl': cep + 'plenum_outlet_coolingTowerLoop.medium.T',
            'ctwr': ctl + 'volCTWR.medium.T', 'twr_in': ctl + 'coolingTower[1].plenum_inlet.medium.T',
            'twr_out': ctl + 'coolingTower[1].plenum_outlet.medium.T', 'ctl_out': ctl + 'plenum_outlet.medium.T',
            'ctws1': ctl + 'volCTWS1.medium.T', 'ptc': ctl + 'pumpTrain[1].volume.medium.T', 'ctws2': ctl + 'volCTWS2.medium.T'}[n]


def _cb(c, rest):
    return f'simulator[1].datacenter[1].computeBlock[{c + 1}].' + rest


CONTROLLER_STATES = {   # plant state key -> FMU state name pattern (c: compute block, i: cell)
    'cv_I': 'cdu[1].controls.PID_CDUCV.PID.I.y', 'cv_D': 'cdu[1].controls.PID_CDUCV.PID.D.x',
    'cv_f1': 'cdu[1].controls.filter.x[1]', 'cv_f2': 'cdu[1].controls.filter.x[2]',
    'p_I': 'cdu[1].controls.PID_CDUP.I.y', 'p_D': 'cdu[1].controls.PID_CDUP.D.x',
    'p_f1': 'cdu[1].controls.filter_CDUP.x[1]', 'p_f2': 'cdu[1].controls.filter_CDUP.x[2]',
}
GLOBAL_STATES = {
    'htwp_I': 'simulator[1].centralEnergyPlant[1].hotWaterLoop[1].controls.HTWP_speed.PID_HTWP.PID.I.y',
    'htwp_f1': 'simulator[1].centralEnergyPlant[1].hotWaterLoop[1].controls.HTWP_speed.filter.x[1]',
    'htwp_f2': 'simulator[1].centralEnergyPlant[1].hotWaterLoop[1].controls.HTWP_speed.filter.x[2]',
    'byp_I': 'simulator[1].datacenter[1].controls.PID_bypassCV.PID.I.y',
    'byp_D': 'simulator[1].datacenter[1].controls.PID_bypassCV.PID.D.x',
    'byp_f1': 'simulator[1].datacenter[1].controls.filter.x[1]',
    'byp_f2': 'simulator[1].datacenter[1].controls.filter.x[2]',
    'fan_I0': 'simulator[1].centralEnergyPlant[1].coolingTowerLoop[1].coolingTower[1].cell[1].conFan.I.y',
    'fan_I1': 'simulator[1].centralEnergyPlant[1].coolingTowerLoop[1].coolingTower[1].cell[2].conFan.I.y',
}


def fmu_state_names():
    """Every FMU name the initial state (and a validation start state) is read from."""
    names = [fmu_volume_name(n) for n, _, _ in VOLS]
    names += [_cb(c, v) for v in CONTROLLER_STATES.values() for c in range(N_CB)]
    return names + list(GLOBAL_STATES.values())


# ---------------------------------------------------------------- inputs / outputs by FMU name
def _input_names(n_racks=1, n_cdu=N_CB):
    """FMU input name -> (kind, CDU, (rack, blade group) or None). Rack r > 0 (n_racks=3) is cabinet_<r + 1>; CDUs
    beyond the FMU's 5 continue the numbering (computeBlock_6, ...)."""
    names = {}
    for c in range(n_cdu):
        p = f'simulator_1_datacenter_1_computeBlock_{c + 1}_'
        for r in range(n_racks):
            for k in range(3):
                names[p + f'cabinet_{r + 1}_sources_ComputePowerBlade{k + 1}'] = ('power', c, (r, k))
                names[p + f'cabinet_{r + 1}_sources_Valve_Stpts[{k + 1}]'] = ('valve', c, (r, k))
        names[p + 'cdu_1_sources_Tsec_supply_nom_RL'] = ('tsup', c, None)
        names[p + 'cdu_1_sources_dp_nom_RL'] = ('dpset', c, None)
    names['simulator_1_centralEnergyPlant_1_coolingTowerLoop_1_sources_Towb'] = ('twb', None, None)
    names['simulator_1_centralEnergyPlant_1_coolingTowerLoop_1_sources_CT_RL_stpt'] = ('ctset', None, None)
    return names



class PythonPlant:
    """Drop-in for the pyfmi model object of the FMU. dt: internal fixed step (s). n_racks: racks
    simulated per CDU (1: the FMU's structure, one rack x3; 3: three racks with their own load and valves, set and read
    as cabinet[2], cabinet[3]). n_cdu: compute blocks on the shared facility loop (5: the FMU; see the module doc)."""

    def __init__(self, dt=1.0, n_racks=1, n_cdu=N_CB):
        assert n_racks in (1, 3), n_racks
        self.dt = dt
        self.tp = Topology(n_racks, n_cdu)
        self.n_cdu, self.k = n_cdu, self.tp.k
        self.tower = TowerCell()
        with open(DATA) as f:
            data = json.load(f)
        self.ua_u1 = np.array(data['ua_table']['u1'])        # secondary volume flow (m3/s)
        self.ua_u2 = np.array(data['ua_table']['u2'])        # primary volume flow (m3/s)
        self.ua_tab = np.array(data['ua_table']['table']) * 1e3 * data['ua_table']['UA_corr_mod']   # W/K
        self.init_values = data['initial_state']
        self._outputs = self._output_map()
        self.reset()

    # ------------------------------------------------------------ state
    def reset(self):
        iv = self.init_values
        N = self.n_cdu
        fmu_cb = lambda n: re.sub(r'^cb(\d+)\.', lambda m: f'cb{int(m.group(1)) % N_CB}.', n)   # extra CDUs: CDU c mod 5
        s = {'t': 0.0, 'T': np.array([iv[fmu_volume_name(fmu_cb(n))] for n, _, _ in self.tp.VOLS], float)}
        R = self.tp.n_racks
        s['u'] = {'power': np.zeros((N, R, 3)), 'valve': np.full((N, R, 3), 1 / 3), 'tsup': np.full(N, 28.0),
                  'dpset': np.full(N, 27.5), 'twb': 298.15, 'ctset': 298.15 + 10 * 5 / 9}
        st = {k: np.array([iv[_cb(c % N_CB, v)] for c in range(N)]) for k, v in CONTROLLER_STATES.items()}
        st.update({k: float(iv[v]) for k, v in GLOBAL_STATES.items()})
        s['pid_cv'] = PID(-0.9, 35.0, 9.0, 0.05, 1.0, deadband=0.3, dbr=0.1, I0=st['cv_I'], D0=st['cv_D'])
        s['f_cv'] = Filter(5e-4, 0.0); s['f_cv'].x = np.array([st['cv_f1'], st['cv_f2']])
        s['pid_p'] = PID(0.1, 100.0, 30.0, 52.0, 75.0, I0=st['p_I'], D0=st['p_D'])
        s['f_p'] = Filter(1e-3, 0.0); s['f_p'].x = np.array([st['p_f1'], st['p_f2']])
        s['pid_htwp'] = PID(14.8, 30.0, 0.0, 53.0, 72.0, yb=53.0, deadband=2.0, dbr=0.5, I0=st['htwp_I'])
        s['f_htwp'] = Filter(1e-3, 0.0); s['f_htwp'].x = np.array([st['htwp_f1'], st['htwp_f2']])
        s['pid_byp'] = PID(0.1, 100.0, 10.0, 0.2, 1.0, deadband=2.0, dbr=0.5, I0=st['byp_I'], D0=st['byp_D'])
        s['f_byp'] = Filter(1e-3, 0.0); s['f_byp'].x = np.array([st['byp_f1'], st['byp_f2']])
        s['pid_fan'] = PID(1.0, 60.0, 0.0, 0.0, 1.0, reverse=True, I0=np.array([st['fan_I0'], st['fan_I1']]))
        s['fan_y'] = np.zeros(N_CELL)
        s['m_sec'] = np.full(N, 16.0)             # Newton warm starts
        s['m_pt'] = np.array([64.0, 64.0, 3.4, 3.4])
        s['hyd'] = {}
        self.s = s
        self._hydraulics()                      # flows, pump powers and measured Δp at the start state
        return None

    # FMU-interface no-ops / aliases
    def setup_experiment(self, *args, **kwargs):
        return None

    def initialize(self, *args, **kwargs):
        return None

    def get_fmu_state(self):
        return copy.deepcopy(self.s)

    def set_fmu_state(self, state):
        self.s = copy.deepcopy(state)

    def free_fmu_state(self, state):
        return None

    def set_state_from_fmu(self, values):
        """Start from an FMU state (dict FMU name -> value for fmu_state_names()), e.g. a recorded warm plant."""
        self.init_values = {**self.init_values, **values}
        self.reset()

    # ------------------------------------------------------------ hydraulics
    def _hydraulics(self):
        s, u, h = self.s, self.s['u'], self.s['hyd']
        T = s['T']
        # compute blocks: CDU pumps against HEX secondary + the 3 racks in parallel (1 rack: 3 identical copies)
        op = u['valve']                                  # (CDU, rack, blade group)
        g = np.where(op > 0, 1.0 / (R_BRANCH + 1.0 / (K_BRANCH * np.maximum(op, 1e-12)) + np.array([0, 0, R_BRANCH])), 0.0)
        r_par = 1.0 / np.maximum(g.sum(axis=2), 1e-15)  # (CDU, rack)
        r_rack = 2 * R_DP_RACK + r_par
        r_racks = r_rack[:, 0] / 3 if self.tp.n_racks == 1 else 1.0 / np.sum(1.0 / r_rack, axis=1)
        r_loop = R_HEX_SEC + r_racks
        n_cdu = s['f_p'].y * 35.0                       # Nrel (%) -> rpm, N_nominal = 3500
        rho = density(T[self.tp.PIC], P_SEC)
        m = s['m_sec'].copy()
        for _ in range(30):
            dp, ddp = CDUP_CURVE.dp(m / 2 / rho, n_cdu, rho)
            f = dp - r_loop * m
            dm = -f / (ddp / (2 * rho) - r_loop)
            m = np.clip(m + dm, 1e-3, 80.0)
            if np.all(np.abs(dm) < 1e-7):
                break
        s['m_sec'] = m
        dp_pump, _ = CDUP_CURVE.dp(m / 2 / rho, n_cdu, rho)
        h['sec'] = m
        h['cdu_w'] = CDUP_CURVE.power(m / 2 / rho, dp_pump)       # per pump
        h['dp_rack_psi'] = r_racks * m / PSI
        m_rack = (m / 3)[:, None] if self.tp.n_racks == 1 else m[:, None] * r_racks[:, None] / r_rack
        h['rack'] = m_rack                              # (CDU, rack)
        h['br'] = (r_par * m_rack)[..., None] * g       # (CDU, rack, blade group)
        # facility loop: 4 pump trains in parallel against the rest of the loop. Flows here are per facility copy; the
        # topology's edge multipliers scale them by k (each CDU's own primary flow 'pri' is not scaled)
        op_cv = np.clip(s['f_cv'].y, 1e-6, None)
        r_cdu_pri = 2 * R_CDU_IO + 2 * R_CDU_DP + 1.0 / (K_CV * op_cv) + R_HEX_PRI
        op_b = max(s['f_byp'].y, 1e-6)
        r_byp = 1.0 / (K_BYPASS * op_b) + R_BYPASS_PIPE
        r_dc = 1.0 / (np.sum(1.0 / r_cdu_pri) / self.k + 1.0 / r_byp)     # per facility copy (k = n_cdu / 5)
        r_ehx = R_TO_EHX + 1.0 / (K_EHX_A * EHX_OPEN) + R_EHX_1
        r_ehx_par = 1.0 / np.sum(1.0 / r_ehx)
        r_ext = r_ehx_par + 2 * R_E102 + 2 * R_CEP_IO + 2 * R_DC_IO + r_dc
        op_pt = s.get('pt_valve', np.array([1.0, 1.0, 0.01, 0.01]))
        n_htw = s['f_htwp'].y * 17.85
        rho_f = density(T[self.tp.IDX['htwr1']], P_FAC)
        mp = s['m_pt'].copy()
        for _ in range(30):
            dp, ddp = HTWP_CURVE.dp(mp / rho_f, n_htw, rho_f)
            F = dp - mp / (K_PT_HTW * op_pt) - r_ext * mp.sum()
            J = np.diag(ddp / rho_f - 1.0 / (K_PT_HTW * op_pt)) - r_ext
            d = np.linalg.solve(J, -F)
            mp = np.clip(mp + d, 1e-4, 400.0)
            if np.max(np.abs(d)) < 1e-7:
                break
        s['m_pt'] = mp
        M = mp.sum()
        dp_pt, _ = HTWP_CURVE.dp(mp / rho_f, n_htw, rho_f)
        h['pt'], h['fac'] = mp, M
        h['htwp_w'] = HTWP_CURVE.power(mp / rho_f, dp_pt)
        dp_dc = M * r_dc
        h['pri'], h['byp'] = dp_dc / r_cdu_pri, dp_dc / r_byp
        h['e1'] = M * r_ehx_par / r_ehx
        h['dp_htw_psi'] = M * (2 * R_CEP_IO + 2 * R_DC_IO + r_dc) / PSI
        # tower loop (fixed pump speed and openings: solved once)
        if 'ct' not in h:
            self._tower_hydraulics()
        h['pump_heat_cdu'] = 2 * h['cdu_w']
        # CDU heat-exchanger UA from the table (secondary, primary volume flows), linear interpolation/extrapolation
        h['ua'] = self._ua(m / rho, h['pri'] / density(T[self.tp.PICDU], P_FAC))

    def _tower_hydraulics(self):
        from scipy.optimize import brentq
        h, T = self.s['hyd'], self.s['T']
        r_e2 = 1.0 / (K_EHX_B * EHX_OPEN) + R_EHX_2
        r_e2_par = 1.0 / np.sum(1.0 / r_e2)
        r_lin = 1.0 / K_PT_CTW + R_CTW_LIN + r_e2_par
        a = 1.0 / K_CELL_VALVE                    # cell valves open (staging: both cells on)

        def m_cell(dpc):                          # a m + (m/k)^2 = dpc
            q = 1.0 / K_PREDRO ** 2
            return (-a + np.sqrt(a * a + 4 * q * dpc)) / (2 * q)
        rho = density(T[self.tp.IDX['ctws1']], P_CTW)
        n = CT_PUMP_NREL * 17.80

        def f(mt):
            dpc = brentq(lambda x: N_CELL * m_cell(x) - mt, 0.0, 1e7)
            return CTWP_CURVE.dp(mt / rho, n, rho)[0] - r_lin * mt - dpc
        mt = brentq(f, 1.0, 400.0)
        h['ct'] = mt
        h['cell'] = np.full(N_CELL, mt / N_CELL)
        h['e2'] = mt * r_e2_par / r_e2
        h['ctwp_w'] = CTWP_CURVE.power(mt / rho, CTWP_CURVE.dp(mt / rho, n, rho)[0])

    def _ua(self, v_sec, v_pri):
        """Bilinear interpolation with linear extrapolation in the UA table (rows: secondary, columns: primary)."""
        def idx(grid, x):
            i = np.clip(np.searchsorted(grid, x) - 1, 0, len(grid) - 2)
            return i, (x - grid[i]) / (grid[i + 1] - grid[i])
        i, a = idx(self.ua_u1, v_sec)
        j, b = idx(self.ua_u2, v_pri)
        t = self.ua_tab
        return (t[i, j] * (1 - a) * (1 - b) + t[i + 1, j] * a * (1 - b) + t[i, j + 1] * (1 - a) * b
                + t[i + 1, j + 1] * a * b)

    # ------------------------------------------------------------ one fixed step
    def _substep(self, dt):
        s, u, h = self.s, self.s['u'], self.s['hyd']
        self._hydraulics()
        T = s['T']
        n = len(T)
        flows = np.zeros(len(self.tp.FLOWS))
        for c in range(self.n_cdu):
            flows[self.tp.FIDX[f'sec{c}']] = h['sec'][c]
            flows[self.tp.FIDX[f'pri{c}']] = h['pri'][c]
            for r in range(self.tp.n_racks):
                f, br = f'br{c}{_rk(r)}', h['br'][c, r]
                for k in range(3):
                    flows[self.tp.FIDX[f'{f}_{k}']] = br[k]
                flows[self.tp.FIDX[f + '_12']] = br[1] + br[2]
                flows[self.tp.FIDX[f + '_01']] = br[0] + br[1]
                if self.tp.n_racks > 1:
                    flows[self.tp.FIDX[f'rack{c}_{r}']] = h['rack'][c, r]
        flows[self.tp.FIDX['byp']], flows[self.tp.FIDX['fac']], flows[self.tp.FIDX['ct']] = h['byp'], h['fac'], h['ct']
        for i in range(N_PT):
            flows[self.tp.FIDX[f'pt{i}']] = h['pt'][i]
        for j in range(N_EHX):
            flows[self.tp.FIDX[f'e1_{j}']], flows[self.tp.FIDX[f'e2_{j}']] = h['e1'][j], h['e2'][j]
        for i in range(N_CELL):
            flows[self.tp.FIDX[f'cell{i}']] = h['cell'][i]
        mc = CP * flows[self.tp.E_FLOW] * self.tp.E_MULT
        if self.n_cdu > SPARSE_ABOVE:
            return self._substep_sparse(dt, mc)
        A = np.zeros((n, n))
        np.add.at(A, (self.tp.E_DST, self.tp.E_DST), -mc)
        np.add.at(A, (self.tp.E_DST, self.tp.E_SRC), mc)
        b = np.zeros(n)
        # economizer heat exchangers: Q = UA CF / nV (T1 - T2) per node pair
        G = self.k * UA_EHX * CF_EHX / 5 * np.repeat(EHX_OPEN * 0 + 1, 5)
        np.add.at(A, (self.tp.EHX_A, self.tp.EHX_A), -G); np.add.at(A, (self.tp.EHX_A, self.tp.EHX_B), G)
        np.add.at(A, (self.tp.EHX_B, self.tp.EHX_B), -G); np.add.at(A, (self.tp.EHX_B, self.tp.EHX_A), G)
        # CDU heat exchangers (inlet-temperature difference): Q = UA (T_sec,in - T_pri,in), split over the 5 node pairs
        ua5 = h['ua'] / 5
        for c in range(self.n_cdu):
            for k in range(5):
                A[self.tp.HS[c, k], self.tp.POC[c]] -= ua5[c]; A[self.tp.HS[c, k], self.tp.PICDU[c]] += ua5[c]
                A[self.tp.HP[c, k], self.tp.POC[c]] += ua5[c]; A[self.tp.HP[c, k], self.tp.PICDU[c]] -= ua5[c]
        # heat inputs: blade groups, pumps (all shaft power heats the fluid)
        b[self.tp.CC.ravel()] += u['power'].ravel()
        b[self.tp.PIC] += h['pump_heat_cdu']
        b[self.tp.IDX['htwr2']] += self.k * h['htwp_w'].sum()
        b[self.tp.IDX['ctws2']] += self.k * h['ctwp_w']
        # tower cells: water leaves at wet-bulb + approach; heat = m cp (T_target - T_in), T_target explicit
        y = s['fan_y']
        T_in, T_out = T[self.tp.PCELL], T[self.tp.CTVOL]
        app = self.tower.approach(y, h['cell'], T_in, T_out, u['twb'])
        target = u['twb'] + app
        mcc = self.k * CP * h['cell']
        A[self.tp.CTVOL, self.tp.PCELL] -= mcc
        b[self.tp.CTVOL] += mcc * target
        h['tower_q'] = mcc * (target - T_in)
        # backward Euler
        C = self.tp.MASS * CP / dt
        A[np.arange(n), np.arange(n)] -= C
        s['T'] = np.linalg.solve(-A, C * T + b)
        self._controllers(dt)

    def _substep_sparse(self, dt, mc):
        """The same step with a sparse matrix (n_cdu > SPARSE_ABOVE: the dense solve grows as N^3)."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.linalg import spsolve
        s, u, h, tp = self.s, self.s['u'], self.s['hyd'], self.tp
        T = s['T']
        n = len(T)
        G = np.full(len(tp.EHX_A), self.k * UA_EHX * CF_EHX / 5)
        ua5 = np.repeat(h['ua'] / 5, 5)
        HS, HP = tp.HS.ravel(), tp.HP.ravel()
        POC, PICDU = np.repeat(tp.POC, 5), np.repeat(tp.PICDU, 5)
        y = s['fan_y']
        T_in, T_out = T[tp.PCELL], T[tp.CTVOL]
        target = u['twb'] + self.tower.approach(y, h['cell'], T_in, T_out, u['twb'])
        mcc = self.k * CP * h['cell']
        C = tp.MASS * CP / dt
        rows = np.concatenate([tp.E_DST, tp.E_DST, tp.EHX_A, tp.EHX_A, tp.EHX_B, tp.EHX_B, HS, HS, HP, HP, tp.CTVOL,
                               np.arange(n)])
        cols = np.concatenate([tp.E_DST, tp.E_SRC, tp.EHX_A, tp.EHX_B, tp.EHX_B, tp.EHX_A, POC, PICDU, POC, PICDU,
                               tp.PCELL, np.arange(n)])
        vals = np.concatenate([-mc, mc, -G, G, -G, G, -ua5, ua5, ua5, -ua5, -mcc, -C])
        A = coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsc()      # duplicates are summed
        b = np.zeros(n)
        b[tp.CC.ravel()] += u['power'].ravel()
        b[tp.PIC] += h['pump_heat_cdu']
        b[tp.IDX['htwr2']] += self.k * h['htwp_w'].sum()
        b[tp.IDX['ctws2']] += self.k * h['ctwp_w']
        b[tp.CTVOL] += mcc * target
        h['tower_q'] = mcc * (target - T_in)
        s['T'] = spsolve(-A, C * T + b)
        self._controllers(dt)

    def _controllers(self, dt):
        s, u, h = self.s, self.s['u'], self.s['hyd']
        T = s['T']
        # controllers (exact-discretized filters, explicit integrators)
        y_cv = s['pid_cv'].step(u['tsup'], T[self.tp.PIC] - 273.15, dt)
        s['f_cv'].step(y_cv, dt)
        y_p = s['pid_p'].step(u['dpset'], h['dp_rack_psi'], dt)
        s['f_p'].step(y_p, dt)
        y_h = s['pid_htwp'].step(23.8, h['dp_htw_psi'], dt)
        s['f_htwp'].step(y_h, dt)
        y_b = s['pid_byp'].step(max(h['fac'], M_MIN_DC), h['fac'], dt)
        s['f_byp'].step(y_b, dt)
        s['fan_y'] = s['pid_fan'].step(np.full(N_CELL, u['ctset']), T[self.tp.CTVOL], dt)
        h['pfan'] = self.k * self.tower.fan_power(s['fan_y'])
        s['t'] += dt

    def do_step(self, current_t=None, step_size=15.0, new_step=True):
        n = max(1, int(round(step_size / self.dt)))
        with threadpool_limits(1):     # small dense solves: one BLAS thread is faster and leaves the server free
            for _ in range(n):
                self._substep(step_size / n)
        return 0

    # ------------------------------------------------------------ get / set by FMU name
    def set(self, names, values):
        if isinstance(names, str):
            names, values = [names], [values]
        u = self.s['u']
        for name, v in zip(names, np.ravel(values)):
            kind, c, k = self.tp.INPUTS[name]
            if kind in ('power', 'valve'):
                u[kind][c][k] = float(v)
            elif kind in ('tsup', 'dpset'):
                u[kind][c] = float(v)
            else:
                u[kind] = float(v)

    def get(self, names):
        single = isinstance(names, str)
        out = [np.array([float(self._value(n))]) for n in ([names] if single else names)]
        return out[0] if single else out

    def _value(self, name):
        if name in self.tp.INPUTS:
            kind, c, k = self.tp.INPUTS[name]
            v = self.s['u'][kind]
            return v[c][k] if k is not None else (v[c] if c is not None else v)
        f = self._outputs.get(name)
        if f is None:
            raise KeyError(f'PythonPlant does not provide {name!r}')
        return f()

    def _output_map(self):
        s = lambda: self.s
        out = {}
        for c in range(self.n_cdu):
            b = f'simulator[1].datacenter[1].computeBlock[{c + 1}].'
            for r in range(self.tp.n_racks):
                for k in range(3):
                    out[b + f'cabinet[{r + 1}].boundary_{k + 1}.port.T'] = (lambda c=c, r=r, k=k: s()['T'][self.tp.CC[c, r, k]])
                out[b + f'cabinet[{r + 1}].m_flow'] = lambda c=c, r=r: s()['hyd']['rack'][c, r]     # Python plant only
            out[b + 'cdu[1].CDUP.W'] = lambda c=c: s()['hyd']['cdu_w'][c]
            out[b + 'cdu[1].CDUP.nParallel'] = lambda: 2.0
            out[b + 'cdu[1].CDUP.m_flow'] = lambda c=c: s()['hyd']['sec'][c] / 2
            out[b + 'cdu[1].CabSup_pT.T'] = lambda c=c: s()['T'][self.tp.PIC[c]]
            out[b + 'cdu[1].CabRet_pT.T'] = lambda c=c: s()['T'][self.tp.POC[c]]
            out[b + 'cdu[1].valveCDU.m_flow'] = lambda c=c: s()['hyd']['pri'][c]
            out[b + 'cdu[1].HEX.CDU_HEX.Q_flow'] = lambda c=c: -s()['hyd']['ua'][c] * (s()['T'][self.tp.POC[c]] - s()['T'][self.tp.PICDU[c]])
        ct = 'simulator[1].centralEnergyPlant[1].coolingTowerLoop[1].'
        for i in range(N_CELL):
            out[ct + f'coolingTower[1].cell[{i + 1}].CT.PFan'] = lambda i=i: s()['hyd'].get('pfan', np.zeros(N_CELL))[i]
            out[ct + f'coolingTower[1].cell[{i + 1}].CT.TLvg'] = lambda i=i: s()['T'][self.tp.CTVOL[i]]
            out[ct + f'coolingTower[1].cell[{i + 1}].CT.y'] = lambda i=i: s()['fan_y'][i]
            out[ct + f'coolingTower[1].cell[{i + 1}].waterSPTLvg'] = lambda: s()['u']['ctset']
        out[ct + 'pumpTrain[1].pump.W'] = lambda: self.k * s()['hyd']['ctwp_w']
        out[ct + 'pumpTrain[1].pump.m_flow'] = lambda: s()['hyd']['ct']
        htw = 'simulator[1].centralEnergyPlant[1].hotWaterLoop[1].'
        for i in range(N_PT):
            out[htw + f'pumpTrain[{i + 1}].pump.W'] = lambda i=i: self.k * s()['hyd']['htwp_w'][i]
            out[htw + f'pumpTrain[{i + 1}].pump.m_flow'] = lambda i=i: s()['hyd']['pt'][i]
        out[htw + 'TP_HTWS.T'] = lambda: s()['T'][self.tp.IDX['poi']]
        out[htw + 'TP_HTWR.T'] = lambda: s()['T'][self.tp.IDX['pii']]
        # staging (fixed, as in every FMU run), volume flows and the first economizer's port temperatures
        out[ct + 'controls.CT_Staging.nCT'] = lambda: float(N_CELL)
        out[htw + 'controls.EHX_Staging.nEHX'] = lambda: 3.0
        for j in range(N_EHX):
            out[htw + f'controls.EHX_Staging.valveEHXs[{j + 1}]'] = lambda j=j: EHX_OPEN[j]
        for c in range(self.n_cdu):
            out[f'simulator[1].datacenter[1].computeBlock[{c + 1}].cdu[1].CDUP.V_flow'] = \
                lambda c=c: s()['hyd']['sec'][c] / 2 / density(s()['T'][self.tp.PIC[c]], P_SEC)
        for i in range(N_PT):
            out[htw + f'pumpTrain[{i + 1}].pump.V_flow'] = lambda i=i: s()['hyd']['pt'][i] / density(s()['T'][self.tp.IDX['htwr1']], P_FAC)
        out[ct + 'pumpTrain[1].pump.V_flow'] = lambda: s()['hyd']['ct'] / density(s()['T'][self.tp.IDX['ctws1']], P_CTW)
        ehx = htw + 'EHX1[1].HTWP_EHX_HEX.'
        out[ehx + 'sensor_T_a1.y'] = lambda: s()['T'][self.tp.IDX['htwr2']]
        out[ehx + 'sensor_T_b1.y'] = lambda: s()['T'][self.tp.IDX['e1_0_5']]
        out[ehx + 'sensor_T_a2.y'] = lambda: s()['T'][self.tp.IDX['pi_a2']]
        out[ehx + 'sensor_T_b2.y'] = lambda: s()['T'][self.tp.IDX['e2_0_5']]
        return out
