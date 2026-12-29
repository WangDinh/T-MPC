"""Outdoor weather from the NTU TDC 2.0 testbed dataset (Singapore, Sep 2022 - Feb 2023), at tmpc.paths.NTU_DIR.

SensorGW-2 holds two outdoor temperature/humidity sensors, OATH1 and OATH2: one tab-separated file per day, no
header, columns (timestamp, temperature °C, relative humidity %), ~30 s sampling, '-' for missing samples.
The FMU's cooling tower needs wet-bulb temperature, which is derived here with Stull's (2011) formula.
"""
import numpy as np
import pandas as pd

from tmpc.paths import NTU_DIR

OUTDOOR_SENSORS = ("OATH1", "OATH2")


def load_outdoor(sensor="OATH1"):
    """All days of one outdoor sensor: DataFrame indexed by timestamp with temp_C and rh_pct."""
    files = sorted((NTU_DIR / "SensorGW-2").glob(f"*/{sensor}-*.csv"))
    if not files:
        raise FileNotFoundError(f"no {sensor} files under {NTU_DIR / 'SensorGW-2'}")
    frames = [pd.read_csv(f, sep="\t", header=None, names=["timestamp", "temp_C", "rh_pct"],
                          parse_dates=["timestamp"], na_values=["-"]) for f in files]
    df = pd.concat(frames, ignore_index=True).sort_values("timestamp")
    return df.drop_duplicates("timestamp").set_index("timestamp")


def stull_wetbulb(temp_c, rh_pct):
    """Wet-bulb temperature (°C) from dry-bulb (°C) and relative humidity (%), Stull (2011), J. Appl. Meteor.
    Climatol. 50, 2267-2269. Valid for RH 5-99 %, T -20-50 °C, near sea-level pressure; error within ±1 °C."""
    t, rh = np.asarray(temp_c, float), np.asarray(rh_pct, float)
    return (t * np.arctan(0.151977 * np.sqrt(rh + 8.313659)) + np.arctan(t + rh) - np.arctan(rh - 1.676331)
            + 0.00391838 * rh ** 1.5 * np.arctan(0.023101 * rh) - 4.686035)
