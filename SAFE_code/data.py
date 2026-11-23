"""Seoul air-pollution data: loading, data spans, scaling and random loss.

Setup follows Section IV-C of the SAFE paper:
  * data spans: two weeks, one month, three months, eight months, one year
    (all starting 2017-01-01 00:00);
  * negative values, PM values above 1000 ug/m3 and NO2 above 1 ppm are
    treated as unavailable (dropped before anything else);
  * latitude, longitude and time are scaled to [0, 1] over each data span;
  * random loss model: every reading is deleted independently with the
    same loss probability.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

POLLUTANTS = ["PM2.5", "PM10", "NO2"]

# span name -> (number of months, number of days); exactly one is non-zero
SPANS = {
    "2w": (0, 14),
    "1m": (1, 0),
    "3m": (3, 0),
    "8m": (8, 0),
    "1y": (12, 0),
}

UPPER_LIMIT = {"PM2.5": 1000.0, "PM10": 1000.0, "NO2": 1.0}


@dataclass
class Readings:
    """All available readings of one pollutant over one data span."""
    xy: np.ndarray      # (N, 2) scaled (lon, lat) in [0, 1]
    t: np.ndarray       # (N,)   scaled time in [0, 1]
    hours: np.ndarray   # (N,)   time in hours from the start of the span
    v: np.ndarray       # (N,)   measured value
    sid: np.ndarray     # (N,)   station id (int)

    def subset(self, mask):
        return Readings(self.xy[mask], self.t[mask], self.hours[mask],
                        self.v[mask], self.sid[mask])

    def __len__(self):
        return len(self.v)


def read_seoul_csv(path):
    cols = ["Measurement date", "Station code", "Latitude", "Longitude"] + POLLUTANTS
    df = pd.read_csv(path, usecols=cols, parse_dates=["Measurement date"])
    return df.sort_values(["Station code", "Measurement date"]).reset_index(drop=True)


def make_span(df, pollutant, span):
    """Cut one data span out of the full table and scale it."""
    months, days = SPANS[span]
    start = df["Measurement date"].min().normalize()
    end = start + (pd.DateOffset(months=months) if months else pd.Timedelta(days=days))

    d = df[(df["Measurement date"] >= start) & (df["Measurement date"] < end)]
    val = d[pollutant].to_numpy(float)
    ok = (val >= 0) & (val <= UPPER_LIMIT[pollutant]) & np.isfinite(val)
    d = d[ok]

    hours = ((d["Measurement date"] - start) / pd.Timedelta(hours=1)).to_numpy(float)
    lat = d["Latitude"].to_numpy(float)
    lon = d["Longitude"].to_numpy(float)

    def scale(a):
        rng = a.max() - a.min()
        return (a - a.min()) / rng if rng > 0 else np.zeros_like(a)

    xy = np.column_stack([scale(lon), scale(lat)])
    t = scale(hours)
    return Readings(xy, t, hours, d[pollutant].to_numpy(float),
                    d["Station code"].to_numpy(int))


def _scale01(a):
    rng = a.max() - a.min()
    return (a - a.min()) / rng if rng > 0 else np.zeros_like(a)


def read_temperature(path):
    """Rome taxi temperature data (CRAWDAD queensu/crowd_temperature).

    Each taxi is treated as a station whose location changes; the paper's
    station identifier is the taxi ID. Dates appear as mm-dd-yy and, for a
    few rows, dd/mm/yyyy; all fall in 1-4 Feb 2014. The data set is a fixed
    set of readings, so there is a single data span ("all")."""
    df = pd.read_csv(path).dropna(subset=["Temperature", "Latitude", "Longitude"])
    raw = df["Date"].str.strip()
    date = pd.to_datetime(raw, format="%m-%d-%y", errors="coerce")
    alt = pd.to_datetime(raw, format="%d/%m/%Y", errors="coerce")
    date = date.fillna(alt)
    clock = pd.to_timedelta(df["Time"].str.split("+").str[0])
    ts = date + clock
    hours = ((ts - ts.min()) / pd.Timedelta(hours=1)).to_numpy(float)
    order = np.lexsort((hours, df["Taxi ID"].to_numpy()))
    df, hours = df.iloc[order], hours[order]
    xy = np.column_stack([_scale01(df["Longitude"].to_numpy(float)),
                          _scale01(df["Latitude"].to_numpy(float))])
    return Readings(xy, _scale01(hours), hours,
                    df["Temperature"].to_numpy(float), df["Taxi ID"].to_numpy(int))


def random_loss(n, loss_prob, seed):
    """Boolean mask of deleted (missing) readings."""
    rng = np.random.default_rng(seed)
    return rng.random(n) < loss_prob


def normalized_error(true_v, est_v):
    """NE = sum|v - v_hat| / sum|v|   (eq. 13)."""
    denom = np.sum(np.abs(true_v))
    return float(np.sum(np.abs(true_v - est_v)) / denom) if denom > 0 else 0.0
