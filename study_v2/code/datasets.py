"""Datasets for the study: loading, cleaning, data spans, random loss.

Every dataset is turned into one table of hourly readings from fixed
stations:  time | station | lat | lon | <one column per variable>.
A data span of one variable is then stored as an hourly grid
X[t, s] (hours x stations) in which NaN means "no reading in the data".
Only cells that hold a reading take part in an experiment: the random loss
model deletes each of them independently with the loss probability.

Datasets
  seoul   Kaggle "Air pollution in Seoul" (bappekim), 25 stations, 2017.
  mumbai  hourly CPCB-style station data, 2023-2025   (file to be supplied)
  delhi   7 stations, meteorological variables          (file to be supplied)
The last two are read with the generic long-format loader; their column
names are set in DATASETS below and may need to be adapted once the files
are available (see README.md).
"""
from dataclasses import dataclass
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))

# span name -> pandas offset from the first hour of the record
SPANS = {
    "2w": pd.Timedelta(days=14),
    "1m": pd.DateOffset(months=1),
    "3m": pd.DateOffset(months=3),
    "8m": pd.DateOffset(months=8),
    "1y": pd.DateOffset(years=1),
}
LOSSES = [0.4, 0.6, 0.8, 0.9]

DATASETS = {
    "seoul": dict(
        path=os.path.join(ROOT, "Adaptive_KnnST", "Hybrid_Aproach", "Seoul_dataset_2017.csv"),
        loader="seoul",
        variables=["PM2.5", "PM10", "NO2"],
        # values outside [low, high] are sensor errors and are treated as unavailable
        valid={"PM2.5": (0, 1000), "PM10": (0, 1000), "NO2": (0, 1)},
        start="2017-01-01",
    ),
    "mumbai": dict(
        # Kaggle jibin07/mumbai-multi-source-geospatial-air-quality-dataset v2 (CPCB columns only)
        path=os.path.join(ROOT, "study_v2", "data", "mumbai", "Mumbai_CPCB_ERA5_GEOSCF_COASTAL_2023-2025.csv"),
        loader="mumbai",
        variables=["PM2.5", "PM10", "NO2", "O3"],
        valid={"PM2.5": (0, 1000), "PM10": (0, 1500), "NO2": (0, 1000), "O3": (0, 1000)},
        start="2023-01-01",
    ),
}
# robustness check of the Mumbai cleaning rule (results kept apart, in results_robust/)
for _rule in ("loose", "strict"):
    DATASETS[f"mumbai_{_rule}"] = dict(DATASETS["mumbai"], clean=_rule)
DATASETS.update({
    "delhi": dict(
        # Kaggle siddharthdongardive/delhi-air-quality-monitoring-dataset-2023-2026 (DPCC/CPCB
        # CAAQMS telemetry); station coordinates from the CPCB list of CAAQM stations
        path=os.path.join(ROOT, "study_v2", "data", "delhi", "caaqms_hourly.csv"),
        stations=os.path.join(ROOT, "study_v2", "data", "delhi", "delhi_stations_cpcb.csv"),
        loader="delhi",
        variables=["temperature", "humidity", "pressure"],
        valid={"temperature": (-5, 55), "humidity": (1, 100), "pressure": (950, 1050)},
        start="2024-01-01",          # first hour at which all seven stations report
    ),
})

STUCK_HOURS = 24   # a value repeated unchanged for this many hours or more = stuck sensor


@dataclass
class Grid:
    """One variable over one data span on an hourly station grid."""
    X: np.ndarray        # (T, S) values, NaN = no reading
    lon: np.ndarray      # (S,)
    lat: np.ndarray      # (S,)
    stations: np.ndarray # (S,) station ids
    start: pd.Timestamp

    @property
    def cells(self):
        """(rows, cols) of every cell that holds a reading."""
        return np.nonzero(np.isfinite(self.X))

    def n_readings(self):
        return int(np.isfinite(self.X).sum())


# ---------------------------------------------------------------- loaders
def _load_seoul(cfg):
    cols = ["Measurement date", "Station code", "Latitude", "Longitude"] + cfg["variables"]
    df = pd.read_csv(cfg["path"], usecols=cols, parse_dates=["Measurement date"])
    return df.rename(columns={"Measurement date": "time", "Station code": "station",
                              "Latitude": "lat", "Longitude": "lon"})


def _load_delhi(cfg):
    """CAAQMS telemetry of seven Delhi stations. Pressure is reported partly in mmHg
    (about 740) and partly in hPa (about 985), sometimes within one station; values
    below 850 are converted from mmHg to hPa."""
    d = pd.read_csv(cfg["path"], low_memory=False)
    d["time"] = pd.to_datetime(d["timestamp"].str[:19])          # local time (IST)
    p = pd.to_numeric(d["barometric_pressure"], errors="coerce")
    d["pressure"] = p.where(p >= 850, p * 1.33322)
    st = pd.read_csv(cfg["stations"])
    d = d.merge(st[["station_id", "latitude", "longitude"]], on="station_id", how="inner")
    d = d.rename(columns={"station_id": "station", "latitude": "lat", "longitude": "lon"})
    return d[["time", "station", "lat", "lon"] + cfg["variables"]]


def _load_mumbai(cfg):
    """CPCB pollutant columns of the Mumbai multi-source dataset.

    The file has no missing value at all: gaps were filled by the dataset authors
    without a flag. CPCB hourly values are averages of 15-min readings and lie on a
    grid of 1/8; values off that grid (8-12%) are mostly on exact straight lines
    between their neighbours, i.e. interpolated, and are treated as unavailable.
    The three station IDs that average two CPCB stations (cpcb_was_aggregated = 1)
    are not single fixed stations and are left out."""
    src = {"pm25": "PM2.5", "pm10": "PM10", "no2": "NO2", "o3": "O3"}
    d = pd.read_csv(cfg["path"], usecols=["station_id", "timestamp", "latitude", "longitude",
                                          "cpcb_was_aggregated"] + list(src))
    d = d[d["cpcb_was_aggregated"] == 0]
    d["time"] = pd.to_datetime(d["timestamp"], format="%d-%m-%Y %H:%M")
    d = d.sort_values(["station_id", "time"])
    rule = cfg.get("clean", "grid")       # robustness check: "loose" | "grid" (main) | "strict"
    for a, b in src.items():
        x = pd.to_numeric(d[a], errors="coerce")
        on_grid = (x * 8 - (x * 8).round()).abs() < 1e-6
        same = d["station_id"]
        prev, nxt = x.shift(1).where(same.shift(1) == same), x.shift(-1).where(same.shift(-1) == same)
        on_line = ((x - (prev + nxt) / 2).abs() < 1e-6) & (prev != nxt)   # exactly midway, slope != 0
        drop = {"loose": ~on_grid & on_line, "grid": ~on_grid, "strict": ~on_grid | on_line}[rule]
        d[b] = x.where(~drop)
    d = d.rename(columns={"station_id": "station", "latitude": "lat", "longitude": "lon"})
    return d[["time", "station", "lat", "lon"] + cfg["variables"]]


def _drop_stuck(df, variables, hours=STUCK_HOURS):
    """Set to NaN values that stay exactly constant for `hours` or more consecutive hours."""
    for v in variables:
        x = df[v]
        grp = (x != x.shift()) | (df["station"] != df["station"].shift())
        run_id = grp.cumsum()
        run_len = x.groupby(run_id).transform("size")
        df[v] = x.where(~((run_len >= hours) & x.notna()))
    return df


def _load_long(cfg):
    c = cfg["columns"]
    if not os.path.exists(cfg["path"]):
        raise FileNotFoundError(
            f"{cfg['path']} not found. Put the dataset there (long format: one row per "
            f"station and hour) or change DATASETS in datasets.py.")
    df = pd.read_csv(cfg["path"])
    df = df.rename(columns={c["time"]: "time", c["station"]: "station",
                            c["lat"]: "lat", c["lon"]: "lon"})
    df["time"] = pd.to_datetime(df["time"])
    return df[["time", "station", "lat", "lon"] + cfg["variables"]]


def load_table(name):
    """Cleaned hourly table of a dataset (invalid values set to NaN)."""
    cfg = DATASETS[name]
    df = {"seoul": _load_seoul, "delhi": _load_delhi, "mumbai": _load_mumbai}.get(cfg["loader"], _load_long)(cfg)
    df["time"] = df["time"].dt.floor("h")
    for v in cfg["variables"]:
        lo, hi = cfg["valid"][v]
        x = pd.to_numeric(df[v], errors="coerce")
        df[v] = x.where((x >= lo) & (x <= hi))
    # one row per station and hour (mean of duplicates)
    df = (df.groupby(["station", "time"], as_index=False)
            .agg({"lat": "first", "lon": "first", **{v: "mean" for v in cfg["variables"]}}))
    if cfg.get("start"):
        df = df[df["time"] >= pd.Timestamp(cfg["start"])]
    df = df.sort_values(["station", "time"]).reset_index(drop=True)
    if cfg["loader"] in ("delhi", "mumbai"):
        df = _drop_stuck(df, cfg["variables"])
    return df


def make_grid(df, variable, span):
    """Hourly grid of one variable over one data span starting at the first hour."""
    start = df["time"].min().normalize()
    end = start + SPANS[span]
    d = df[(df["time"] >= start) & (df["time"] < end)]
    stations = np.sort(d["station"].unique())
    T = int((end - start) / pd.Timedelta(hours=1))
    X = np.full((T, len(stations)), np.nan)
    col = {s: i for i, s in enumerate(stations)}
    r = ((d["time"] - start) / pd.Timedelta(hours=1)).to_numpy(int)
    c = d["station"].map(col).to_numpy(int)
    X[r, c] = d[variable].to_numpy(float)
    loc = d.groupby("station")[["lon", "lat"]].first().loc[stations]
    keep = np.isfinite(X).any(axis=0)                     # drop stations with no reading
    return Grid(X[:, keep], loc["lon"].to_numpy(float)[keep], loc["lat"].to_numpy(float)[keep],
                stations[keep], start)


def random_loss(n, loss_prob, seed):
    """Boolean mask over the n readings: True = deleted (missing)."""
    return np.random.default_rng(seed).random(n) < loss_prob


def normalized_error(true_v, est_v):
    """NE = sum|v - v_hat| / sum|v|  (as in the KNN-ST paper)."""
    den = np.abs(true_v).sum()
    return float(np.abs(true_v - est_v).sum() / den) if den > 0 else 0.0
