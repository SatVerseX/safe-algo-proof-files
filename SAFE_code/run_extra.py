"""Experiments that complete the unified protocol (every method, every
configuration, ten seeds, the same deletions):

  * compressive sensing on the 60 Seoul configurations      -> results/cs_seoul.csv
  * KNN-ST, SAFE and CS on the Temperature data (4 losses)  -> results/temperature.csv

The seed s gives the same deleted set as in run_seoul.py, so all three
methods are compared on identical deletions.

Usage:  python run_extra.py            (both parts)
        python run_extra.py --part cs  |  --part temperature
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

from data import (POLLUTANTS, SPANS, read_seoul_csv, make_span, read_temperature,
                  random_loss, normalized_error)
from knn_st import StationIndex, knn_st_estimate
from safe import safe_estimate
from cs import cs_estimate

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "..", "Adaptive_KnnST", "Hybrid_Aproach")
LOSSES = [0.4, 0.6, 0.8, 0.9]


def run_cs_seoul(seeds, out):
    df = read_seoul_csv(os.path.join(DATA_DIR, "Seoul_dataset_2017.csv"))
    rows = []
    for pol in POLLUTANTS:
        for span in SPANS:
            data = make_span(df, pol, span)
            for p in LOSSES:
                for seed in range(seeds):
                    miss = random_loss(len(data), p, seed)
                    known, missing = data.subset(~miss), data.subset(miss)
                    t0 = time.perf_counter()
                    est = cs_estimate(known, missing, seed=seed)
                    rows.append(dict(pollutant=pol, span=span, loss=p, seed=seed,
                                     ne_cs=normalized_error(missing.v, est),
                                     time_cs=time.perf_counter() - t0))
                r = pd.DataFrame(rows[-seeds:])
                print(f"CS {pol:5s} {span} loss {p:.1f}: NE {r.ne_cs.mean():.4f}"
                      f"+-{r.ne_cs.std():.4f}  t {r.time_cs.median():.2f}s", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, "cs_seoul.csv"), index=False)


def run_temperature(seeds, out):
    data = read_temperature(os.path.join(DATA_DIR, "crowd_temperature.csv"))
    print(f"Temperature: {len(data)} readings, {len(np.unique(data.sid))} taxis")
    rows = []
    for p in LOSSES:
        for seed in range(seeds):
            miss = random_loss(len(data), p, seed)
            known, missing = data.subset(~miss), data.subset(miss)

            t0 = time.perf_counter()
            idx = StationIndex(known)
            v_knn, _ = knn_st_estimate(idx, missing.xy, missing.t)
            t_knn = time.perf_counter() - t0

            t0 = time.perf_counter()
            v_safe, info = safe_estimate(known, missing)
            t_safe = time.perf_counter() - t0

            t0 = time.perf_counter()
            v_cs = cs_estimate(known, missing, seed=seed)
            t_cs = time.perf_counter() - t0

            rows.append(dict(loss=p, seed=seed, n_known=len(known), n_missing=len(missing),
                             tau=info["tau"], delta=info["delta"],
                             fallback_frac=info["fallback_frac"],
                             ne_knn_st=normalized_error(missing.v, v_knn),
                             ne_safe=normalized_error(missing.v, v_safe),
                             ne_cs=normalized_error(missing.v, v_cs),
                             time_knn_st=t_knn, time_safe=t_safe, time_cs=t_cs))
        r = pd.DataFrame(rows[-seeds:])
        print(f"Temp loss {p:.1f}: KNN-ST {r.ne_knn_st.mean():.4f}+-{r.ne_knn_st.std():.4f} | "
              f"SAFE {r.ne_safe.mean():.4f}+-{r.ne_safe.std():.4f} | CS {r.ne_cs.mean():.4f} | "
              f"SAFE better {(r.ne_safe < r.ne_knn_st).sum()}/{seeds} | tau {r.tau.median():.0f}h "
              f"| fallback {100 * r.fallback_frac.mean():.1f}%", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, "temperature.csv"), index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["cs", "temperature", "all"], default="all")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.part in ("temperature", "all"):
        run_temperature(a.seeds, a.out)
    if a.part in ("cs", "all"):
        run_cs_seoul(a.seeds, a.out)
