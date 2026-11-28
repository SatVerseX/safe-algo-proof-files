"""Run the experiment on one dataset.

For every variable x data span x loss probability x seed, the same
readings are deleted for every method (paired design), and the normalized
error (NE) on the deleted readings and the run time are stored.

Usage (from this folder):
    python run.py seoul                       # full run, 10 seeds
    python run.py seoul --seeds 2 --spans 2w  # quick check
Results are appended to ../results/<dataset>/runs.csv; configurations
already in that file are skipped, so an interrupted run can be resumed.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

from datasets import DATASETS, SPANS, LOSSES, load_table, make_grid, random_loss, normalized_error
import methods as M

HERE = os.path.dirname(os.path.abspath(__file__))

METHODS = {
    "KNN-ST": lambda K, G, r, c, s: (M.knn_st(K, G.lon, G.lat, r, c), {}),
    "KNN-T": lambda K, G, r, c, s: (M.knn_t(K, G.lon, G.lat, r, c), {}),
    "Interp": lambda K, G, r, c, s: (M.interpolation(K, r, c), {}),
    "CS": lambda K, G, r, c, s: (lambda e: (e[0], {"cs_rank": e[1]}))(M.cs(K, r, c, seed=s)),
    "SAFE": lambda K, G, r, c, s: M.proposed_estimate(K, G.lon, G.lat, r, c, seed=s),
    # KNN-ST given the same advantages as SAFE: alpha chosen by the same leave-one-out
    # validation, distances in units of tau and delta (beta = 0: no temporal path)
    "KNN-ST-V": lambda K, G, r, c, s: M.proposed_estimate(K, G.lon, G.lat, r, c, seed=s, gammas=[0.0], betas=[0.0]),
    # ablations of SAFE
    "SAFE-noRes": lambda K, G, r, c, s: M.proposed_estimate(K, G.lon, G.lat, r, c, seed=s, gammas=[0.0]),
    "SAFE-noKNN": lambda K, G, r, c, s: M.proposed_estimate(K, G.lon, G.lat, r, c, seed=s, betas=[1.0]),
    "SAFE-oneBeta": lambda K, G, r, c, s: M.proposed_estimate(K, G.lon, G.lat, r, c, seed=s, per_bin=False),
}

COLUMNS = ["dataset", "variable", "span", "loss", "seed", "method", "n_known", "n_missing",
           "ne", "time_s", "cs_rank", "tau", "delta", "alpha", "gamma", "beta", "val_ne"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=list(DATASETS))
    ap.add_argument("--variables", nargs="+")
    ap.add_argument("--spans", nargs="+", default=list(SPANS))
    ap.add_argument("--losses", nargs="+", type=float, default=LOSSES)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--tag", default="", help="write runs_<tag>.csv (for parallel processes)")
    ap.add_argument("--outroot", default="results", help="results folder (results_robust for the robustness check)")
    args = ap.parse_args()

    out_dir = os.path.join(HERE, "..", args.outroot, args.dataset)
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"runs{'_' + args.tag if args.tag else ''}.csv")
    done = set()
    if os.path.exists(out):
        prev = pd.read_csv(out)
        done = set(zip(prev.variable, prev.span, prev.loss.round(2), prev.seed, prev.method))

    df = load_table(args.dataset)
    variables = args.variables or DATASETS[args.dataset]["variables"]
    for var in variables:
        for span in args.spans:
            G = make_grid(df, var, span)
            rr, cc = G.cells
            print(f"\n=== {args.dataset} {var} {span}: {len(rr)} readings, "
                  f"{G.X.shape[1]} stations, {G.X.shape[0]} hours ===", flush=True)
            for p in args.losses:
                rows = []
                for seed in range(args.seeds):
                    miss = random_loss(len(rr), p, seed)
                    K = G.X.copy()
                    K[rr[miss], cc[miss]] = np.nan
                    qr, qc = rr[miss], cc[miss]
                    truth = G.X[qr, qc]
                    for name in args.methods:
                        if (var, span, round(p, 2), seed, name) in done:
                            continue
                        t0 = time.perf_counter()
                        est, info = METHODS[name](K, G, qr, qc, seed)
                        dt = time.perf_counter() - t0
                        rows.append(dict(dataset=args.dataset, variable=var, span=span, loss=p,
                                         seed=seed, method=name, n_known=int((~miss).sum()),
                                         n_missing=int(miss.sum()),
                                         ne=normalized_error(truth, est), time_s=dt, **info))
                if rows:
                    r = pd.DataFrame(rows).reindex(columns=COLUMNS)
                    r.to_csv(out, mode="a", header=not os.path.exists(out), index=False)
                    s = r.groupby("method").ne.mean()
                    print(f"  loss {p:.1f}: " + "  ".join(f"{k} {v:.4f}" for k, v in s.items()), flush=True)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
