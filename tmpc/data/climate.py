"""Outdoor weather of other sites for the climate comparison: Open-Meteo's historical
hourly reanalysis (ERA5-based, https://open-meteo.com/en/docs/historical-weather-api, CC BY 4.0), downloaded once per
site and period into tmpc.paths.WEATHER_DIR (outside the repo, as the other datasets) and never changed.

Wet-bulb is computed from temperature and relative humidity with Stull's formula, as for the NTU data
(tmpc/data/ntu_weather.py); Open-Meteo's own wet_bulb_temperature_2m is kept in the file as a check.
A climate trace is an existing trace with only its wet-bulb column replaced: the load's clock time is taken as the
site's local time (the same workload run at that site), and the hourly weather is interpolated to the 15 s rows.
"""
import json
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

from tmpc.data.ntu_weather import stull_wetbulb
from tmpc.paths import WEATHER_DIR

SITES = {   # name -> (latitude, longitude, time zone)
    'singapore': (1.35, 103.82, 'Asia/Singapore'),            # hot-humid (as NTU, for a check of the reanalysis)
    'phoenix': (33.45, -112.07, 'America/Phoenix'),           # hot-dry, large daily swing
    'ashburn': (39.04, -77.49, 'America/New_York'),           # humid-continental, the largest data-center hub
    'dublin': (53.35, -6.26, 'Europe/Dublin'),                # temperate maritime, cool
}
URL = 'https://archive-api.open-meteo.com/v1/archive'
VARIABLES = 'temperature_2m,relative_humidity_2m,wet_bulb_temperature_2m'


def hourly(site, start='2023-05-01', end='2023-09-30'):
    """Hourly local-time weather of a site (DataFrame: temp_C, rh_pct, wetbulb_om_C, wetbulb_C), cached as CSV."""
    path = WEATHER_DIR / f'{site}_{start}_{end}.csv'
    if not path.exists():
        lat, lon, tz = SITES[site]
        q = urllib.parse.urlencode(dict(latitude=lat, longitude=lon, start_date=start, end_date=end, hourly=VARIABLES,
                                        timezone=tz))
        with urllib.request.urlopen(f'{URL}?{q}', timeout=60) as r:
            h = json.load(r)['hourly']
        df = pd.DataFrame({'time': pd.to_datetime(h['time']), 'temp_C': h['temperature_2m'],
                           'rh_pct': h['relative_humidity_2m'], 'wetbulb_om_C': h['wet_bulb_temperature_2m']})
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
    df = pd.read_csv(path, parse_dates=['time']).set_index('time')
    df['wetbulb_C'] = stull_wetbulb(df.temp_C, df.rh_pct)
    return df


def wetbulb_on(site, time):
    """Wet-bulb (K) of a site on a grid of local clock times (e.g. a trace's 15 s rows), interpolated in time."""
    s = hourly(site)['wetbulb_C']
    time = pd.DatetimeIndex(time)
    assert time[0] >= s.index[0] and time[-1] <= s.index[-1] + pd.Timedelta(hours=1), (time[0], time[-1])
    return s.reindex(s.index.union(time)).interpolate('time').ffill().reindex(time).to_numpy() + 273.15


def climate_trace(trace, site):
    """An existing trace (tmpc/data/traces.py) with the wet-bulb column of `site`."""
    from tmpc.data.traces import load_trace
    out = load_trace(trace)
    out['trace'] = out['trace'].copy()
    out['trace'][:, -1] = wetbulb_on(site, out['time'])
    out['config'] = {**out['config'], 'weather': f'open-meteo {site}', 'base_trace': trace}
    return out
