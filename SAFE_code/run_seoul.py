"""Repeated-run experiment of Section IV-C on the Seoul air-pollution data:
KNN-ST vs SAFE, 3 pollutants x 5 spans x 4 loss probabilities x N seeds.

Usage (from this folder):
    python run_seoul.py                          # full 600-run experiment
    python run_seoul.py --seeds 1 --spans 2w 1m  # quick check
    python run_seoul.py --rho 0.05 0.15 0.3      # also sweep the fallback threshold
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

from data import POLLUTANTS, SPANS, read_seoul_csv, make_span, random_loss, normalized_error
from knn_st import StationIndex, knn_st_estimate
from safe import safe_estimate, compute_tau, compute_delta

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CSV = os.path.join(HERE, "..", "Adaptive_KnnST", "Hybrid_Aproach", "Seoul_dataset_2017.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=DEFAULT_CSV)
    ap.add_argument("--pollutants", nargs="+", default=POLLUTANTS)
    ap.add_argument("--spans", nargs="+", default=list(SPANS))
    ap.add_argument("--losses", nargs="+", type=float, default=[0.4, 0.6, 0.8, 0.9])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--rho", nargs="+", type=float, default=[0.15])
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--max-lag", type=int, default=168)
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    df = read_seoul_csv(args.csv)
    rows = []

    for pol in args.pollutants:
        for span in args.spans:
            data = make_span(df, pol, span)
            print(f"\n=== {pol} | span {span} | {len(data)} readings | "
                  f"{len(np.unique(data.sid))} stations ===", flush=True)
            for p in args.losses:
                for seed in range(args.seeds):
                    miss = random_loss(len(data), p, seed)
                    known, missing = data.subset(~miss), data.subset(miss)

                    t0 = time.perf_counter()
                    idx = StationIndex(known)
                    v_knn, _ = knn_st_estimate(idx, missing.xy, missing.t, args.k, args.alpha)
                    t_knn = time.perf_counter() - t0
                    ne_knn = normalized_error(missing.v, v_knn)

                    t0 = time.perf_counter()
                    idx = StationIndex(known)
                    tau = compute_tau(idx, args.max_lag)
                    delta = compute_delta(idx)
                    for j, rho in enumerate(args.rho):
                        v_safe, info = safe_estimate(known, missing, args.k, args.alpha, rho,
                                                     tau=tau, delta=delta, index=idx)
                        if j == 0:
                            t_safe = time.perf_counter() - t0
                        rows.append(dict(pollutant=pol, span=span, loss=p, seed=seed, rho=rho,
                                         n_known=len(known), n_missing=len(missing),
                                         tau=tau, delta=delta,
                                         ne_knn_st=ne_knn, ne_safe=normalized_error(missing.v, v_safe),
                                         fallback_frac=info["fallback_frac"],
                                         time_knn_st=t_knn, time_safe=t_safe))
                last = [r for r in rows if r["pollutant"] == pol and r["span"] == span
                        and r["loss"] == p and r["rho"] == args.rho[0]]
                kn = np.array([r["ne_knn_st"] for r in last])
                sf = np.array([r["ne_safe"] for r in last])
                print(f"  loss {p:.1f}: KNN-ST {kn.mean():.4f}+-{kn.std():.4f} | "
                      f"SAFE {sf.mean():.4f}+-{sf.std():.4f} | "
                      f"red {100 * (1 - sf.mean() / kn.mean()):5.2f}% | "
                      f"tau {int(np.median([r['tau'] for r in last]))}h | "
                      f"delta {last[0]['delta']:.2f} | "
                      f"SAFE better in {(sf < kn).sum()}/{len(last)}", flush=True)

    runs = pd.DataFrame(rows)
    runs.to_csv(os.path.join(args.out, "runs.csv"), index=False)

    g = runs.groupby(["rho", "pollutant", "span", "loss"], sort=False)
    summary = g.agg(ne_knn_st_mean=("ne_knn_st", "mean"), ne_knn_st_std=("ne_knn_st", "std"),
                    ne_safe_mean=("ne_safe", "mean"), ne_safe_std=("ne_safe", "std"),
                    tau_median=("tau", "median"), fallback_pct=("fallback_frac", "mean"),
                    time_knn_st=("time_knn_st", "median"), time_safe=("time_safe", "median")).reset_index()
    summary["reduction_pct"] = 100 * (1 - summary.ne_safe_mean / summary.ne_knn_st_mean)
    summary["fallback_pct"] *= 100
    summary.to_csv(os.path.join(args.out, "summary.csv"), index=False)

    print("\n================ OVERALL ================")
    for rho, r in runs.groupby("rho"):
        red = 100 * (1 - r.ne_safe / r.ne_knn_st)
        print(f"rho={rho:.2f}: runs={len(r)}  SAFE better in {(r.ne_safe < r.ne_knn_st).sum()}  "
              f"mean NE {r.ne_safe.mean():.4f} (KNN-ST {r.ne_knn_st.mean():.4f})  "
              f"reduction mean {red.mean():.2f}% min {red.min():.2f}% max {red.max():.2f}%  "
              f"fallback {100 * r.fallback_frac.mean():.1f}%")
    print(f"\nSaved: {os.path.join(args.out, 'runs.csv')}\n       {os.path.join(args.out, 'summary.csv')}")


if __name__ == "__main__":
    main()
