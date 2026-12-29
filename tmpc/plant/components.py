"""Building blocks of the Python plant: fluid properties, pump curves, controllers and the cooling-tower cell.
Each one reproduces the Modelica component the FMU was compiled from (TRANSFORM, Modelica Buildings, ORNL
datacenterCoolingModel); the source is named in each docstring. Values come from the compiled FMU."""
import numpy as np
from scipy.interpolate import Akima1DInterpolator

G = 9.80665

# ---------------------------------------------------------------- coolant (TRANSFORM LinearWaterHot_pT, everywhere)
CP = 5070.7                          # J/(kg K): cp at the 550 K reference point, ~21 % above water
BETA, KAPPA = 1.393044e-3, 5.0433e-9
P_REF, T_REF, D_REF = 15.5e6, 550.0, 772.43   # D_REF fitted to the FMU's densities (matches to 0.01 %)


def density(T, p):
    """Linear fluid: d = d_ref (1 + kappa (p - p_ref) - beta (T - T_ref))."""
    return D_REF * (1.0 + KAPPA * (p - P_REF) - BETA * (T - T_REF))


# ---------------------------------------------------------------- pumps (TRANSFORM Pump_Controlled, CombiTableCurve)
class PumpCurve:
    """Head (m) -> volume flow (m3/s) table at nominal speed, Akima-interpolated (CombiTable1Dv, ContinuousDerivative),
    scaled with the affinity laws: V/(N/N0) = f(head/(N/N0)^2). Power W = dp V / eta, all of it heating the fluid."""

    def __init__(self, table, n_nominal, eta):
        table = np.asarray(table, float)
        head, vflow = table[:, 0], table[:, 1]
        f = Akima1DInterpolator(head, vflow)
        h = np.linspace(head[0], head[-1], 4001)
        v = f(h)
        order = np.argsort(v)                     # invert: V -> head (V decreases with head)
        self.v_grid, self.h_grid = v[order], h[order]
        self.dh_dv = np.gradient(self.h_grid, self.v_grid)
        self.v_max, self.h_max = self.v_grid[-1], self.h_grid[0]
        self.n_nominal, self.eta = n_nominal, eta

    def dp(self, vflow, n_rpm, rho):
        """Pressure rise (Pa) and its derivative d(dp)/d(V) at volume flow vflow (per pump) and speed n_rpm."""
        a = np.maximum(n_rpm / self.n_nominal, 1e-6)
        x = np.clip(vflow / a, 0.0, self.v_max)
        h = np.interp(x, self.v_grid, self.h_grid)
        dh = np.interp(x, self.v_grid, self.dh_dv)
        return rho * G * h * a * a, rho * G * dh * a

    def power(self, vflow, dp):
        return dp * vflow / self.eta


CDUP_CURVE = PumpCurve([[0, 0.0573], [38.5036, 0.04], [53.2157, 0.03], [62.3878, 0.02], [66.0815, 0.008], [68, 0]],
                       n_nominal=3500.0, eta=0.85)
HTWP_CURVE = PumpCurve([[37.82413483, 0.477445061], [41.21240825, 0.46209522], [45.80996943, 0.439577949],
                        [50.88917518, 0.409885084], [55.48229951, 0.378135051], [59.83287611, 0.346382298],
                        [62.72915232, 0.316664942], [65.38189484, 0.28489314], [67.54904892, 0.252090034],
                        [68.9890528, 0.220304627], [69.94445421, 0.18953964], [70.89936264, 0.157748791],
                        [71.36917561, 0.125952499], [71.59693384, 0.095179349], [71.82419909, 0.063380336],
                        [72.03766081, 0.031581323], [72.05146434, 0.002857176]], n_nominal=1785.0, eta=0.835)
CTWP_CURVE = PumpCurve([[17.07658179, 0.521605893], [19.11097601, 0.498855438], [21.88514995, 0.460386486],
                        [24.04284079, 0.421917535], [26.0155867, 0.383448583], [27.86503599, 0.345393276],
                        [29.59118867, 0.306924324], [31.13239641, 0.268455373], [32.24206598, 0.230400066],
                        [32.61195584, 0.191517469], [33.04349401, 0.11499321], [33.10514232, 0.060392118],
                        [33.16679063, 0.000413645]], n_nominal=1780.0, eta=0.612)


# ---------------------------------------------------------------- controllers
class Filter:
    """Modelica.Blocks.Continuous.Filter, low pass, critical damping, order 2, normalized: two identical first-order
    sections. Discretized exactly for an input held over the step, so any step size is stable."""

    def __init__(self, f_cut, x0):
        alpha = np.sqrt(2 ** 0.5 - 1)
        self.tau = alpha / (2 * np.pi * f_cut)
        self.x = np.array([np.asarray(x0, float), np.asarray(x0, float)])

    def step(self, u, dt):
        a = 1.0 - np.exp(-dt / self.tau)
        self.x[0] = self.x[0] + a * (u - self.x[0])
        self.x[1] = self.x[1] + a * (self.x[0] - self.x[1])
        return self.x[1]

    @property
    def y(self):
        return self.x[1]


class PID:
    """TRANSFORM.Controls.LimPID / Modelica LimPID (P on wp*u_s - u_m, D on -u_m with filter Td/Nd, anti-windup
    gain 1/(k Ni), output bias yb), optionally behind the ORNL LimPID_Deadband_dbr: inside |u_s - u_m| < deadband the
    setpoint becomes u_m + dbr (u_s - u_m). `reverse=True` is Buildings' reverseActing=false (error = u_m - u_s).
    Works on arrays (one controller per element). The derivative filter is discretized exactly."""

    def __init__(self, k, Ti, Td=0.0, ymin=-np.inf, ymax=np.inf, yb=0.0, Nd=10.0, Ni=0.9, deadband=None, dbr=0.5,
                 reverse=False, I0=0.0, D0=0.0):
        self.k, self.Ti, self.Td, self.ymin, self.ymax, self.yb = k, Ti, Td, ymin, ymax, yb
        self.Nd, self.Ni, self.deadband, self.dbr, self.sign = Nd, Ni, deadband, dbr, (-1.0 if reverse else 1.0)
        self.I = np.asarray(I0, float).copy()
        self.xd = np.asarray(D0, float).copy()      # state of the derivative block (follows u_m)

    def step(self, us, um, dt):
        us, um = np.asarray(us, float), np.asarray(um, float)
        if self.deadband is not None:
            e0 = us - um
            us = np.where(np.abs(e0) < self.deadband, um + self.dbr * e0, us)
        us, um = self.sign * us, self.sign * um
        if self.Td > 0:                                  # derivative of -u_m; the state follows +u_m (as in the FMU)
            Tf = self.Td / self.Nd
            D = (self.Td / Tf) * (self.xd - um)
            self.xd = self.xd + (1.0 - np.exp(-dt / Tf)) * (um - self.xd)
        else:
            D = 0.0
        y_un = self.k * (us - um + self.I + D) + self.yb
        y = np.clip(y_un, self.ymin, self.ymax)
        self.I = self.I + dt * (us - um + (y - y_un) / (self.k * self.Ni)) / self.Ti
        return y


# ---------------------------------------------------------------- Buildings math helpers
def splice(pos, neg, x, deltax):
    """Buildings.Utilities.Math.Functions.spliceFunction."""
    s = x / deltax
    lim = 0.9999999999
    y = (np.tanh(np.tan(np.clip(s, -lim, lim) * np.pi / 2)) + 1) / 2
    y = np.where(s <= -lim, 0.0, np.where(s >= lim, 1.0, y))
    return pos * y + (1 - y) * neg


def reg_step(x, y1, y2, x_small):
    """Buildings.Utilities.Math.Functions.regStep: y1 for x > x_small, y2 for x < -x_small, smooth in between."""
    z = x / x_small
    mid = z * (z * z - 3) * (y2 - y1) / 4 + (y1 + y2) / 2
    return np.where(x > x_small, y1, np.where(x < -x_small, y2, mid))


def smooth_max(x1, x2, delta):
    return reg_step(x1 - x2, x1, x2, delta)


def _spline_derivatives(x, y):
    """Buildings splineDerivatives with ensureMonotonicity (Fritsch-Carlson)."""
    n = len(x)
    delta = np.diff(y) / np.diff(x)
    d = np.empty(n)
    d[0], d[-1] = delta[0], delta[-1]
    d[1:-1] = (delta[:-1] + delta[1:]) / 2
    for i in range(n - 1):
        if abs(delta[i]) < 1e-15:
            d[i] = d[i + 1] = 0.0
        else:
            a, b = d[i] / delta[i], d[i + 1] / delta[i]
            if a * a + b * b > 9:
                t = 3 / np.sqrt(a * a + b * b)
                d[i], d[i + 1] = delta[i] * a * t, delta[i] * b * t
    return d


def _hermite(x, x1, x2, y1, y2, d1, d2):
    h = x2 - x1
    t = (x - x1) / h
    h00, h10, h01, h11 = 2 * t ** 3 - 3 * t ** 2 + 1, t ** 3 - 2 * t ** 2 + t, -2 * t ** 3 + 3 * t ** 2, t ** 3 - t ** 2
    return h00 * y1 + h10 * h * d1 + h01 * y2 + h11 * h * d2


# ---------------------------------------------------------------- cooling-tower cell (ORNL YorkCalc on Buildings)
YORK_C = np.array([-0.359741205, -0.055053608, 0.0023850432, 0.173926877, -0.0248473764, 0.00048430224,
                   -0.005589849456, 0.0005770079712, -0.00001342427256, 2.84765801111111, -0.121765149, 0.0014599242,
                   1.680428651, -0.0166920786, -0.0007190532, -0.025485194448, 0.0000487491696, 0.00002719234152,
                   -0.0653766255555556, -0.002278167, 0.0002500254, -0.0910565458, 0.00318176316, 0.000038621772,
                   -0.0034285382352, 0.00000856589904, -0.000001516821552])


def york_calc(TRan, TWetBul, FRWat, FRAir):
    """Buildings.Fluid.HeatExchangers.CoolingTowers.Correlations.yorkCalc: approach temperature (K)."""
    c = YORK_C
    Tw = TWetBul - 273.15
    L = smooth_max(1e-4, FRWat, 1e-5) / smooth_max(1e-4, FRAir, 1e-5)
    R = TRan
    return (c[0] + c[1] * Tw + c[2] * Tw * Tw + c[3] * R + c[4] * Tw * R + c[5] * Tw * Tw * R + c[6] * R * R
            + c[7] * Tw * R * R + c[8] * Tw * Tw * R * R + c[9] * L + c[10] * Tw * L + c[11] * Tw * Tw * L
            + c[12] * R * L + c[13] * Tw * R * L + c[14] * Tw * Tw * R * L + c[15] * R * R * L + c[16] * Tw * R * R * L
            + c[17] * Tw * Tw * R * R * L + c[18] * L * L + c[19] * Tw * L * L + c[20] * Tw * Tw * L * L
            + c[21] * R * L * L + c[22] * Tw * R * L * L + c[23] * Tw * Tw * R * L * L + c[24] * R * R * L * L
            + c[25] * Tw * R * R * L * L + c[26] * Tw * Tw * R * R * L * L)


class TowerCell:
    """One cell: YorkCalc approach (forced convection above yMin, free convection below, spliced), fan power from
    the cubic relative-power spline, fan speed from a PI on leaving-water temperature (Buildings LimPID, k=1,
    Ti=60 s, reverseActing=false). Design: 55 kg/s, range 5.56 K, approach 3.89 K at 25.55 °C wet-bulb, 82 kW fan."""
    M_FLOW_NOMINAL, T_RAN_NOMINAL, T_APP_NOMINAL, T_WB_NOMINAL = 55.0, 5.56, 3.89, 298.7
    P_FAN_NOMINAL, Y_MIN, FRA_FRE_CON, LIQ_GAS_RAT_MAX = 0.55 * 149140, 0.3, 0.125, 8.0
    R_V = np.array([0, 0.1, 0.3, 0.6, 1.0])
    R_P = R_V ** 3

    def __init__(self):
        from scipy.optimize import brentq
        fr0 = brentq(lambda f: york_calc(self.T_RAN_NOMINAL, self.T_WB_NOMINAL, f, 1.0) - self.T_APP_NOMINAL, 0.05, 5)
        self.m_wat_nominal = self.M_FLOW_NOMINAL / fr0
        self.d = _spline_derivatives(self.R_V, self.R_P)

    def approach(self, y, m_flow, T_in, T_out, T_wb):
        TRan = T_in - T_out
        FRWat = m_flow / self.m_wat_nominal
        cor = york_calc(TRan, T_wb, FRWat, smooth_max(FRWat / self.LIQ_GAS_RAT_MAX, y, 0.01))
        fre = (1 - self.FRA_FRE_CON) * (T_in - T_wb) + self.FRA_FRE_CON * york_calc(TRan, T_wb, FRWat, 1.0)
        return splice(cor, fre, y - self.Y_MIN + self.Y_MIN / 20, self.Y_MIN / 20)

    def fan_power(self, y):
        y = np.asarray(y, float)
        i = np.clip(np.searchsorted(self.R_V, y, side='left') - 1, 0, len(self.R_V) - 2)
        rel = _hermite(y, self.R_V[i], self.R_V[i + 1], self.R_P[i], self.R_P[i + 1], self.d[i], self.d[i + 1])
        return splice(rel * self.P_FAN_NOMINAL, 0.0, y - self.Y_MIN + self.Y_MIN / 20, self.Y_MIN / 20)
