"""Audit a dataset before it is used as evidence.

    python audit.py seoul            (or mumbai, delhi)

Reports, per variable:
  * time resolution: most common step between consecutive rows of a station
    (and the share of other steps);
  * coverage: share of station-hours holding a reading, per station;
  * gaps: longest run of missing hours and the number of runs per station;
  * signs of gap filling: runs of >= 3 identical consecutive values
    (carried-forward), and runs of >= 4 values on an exact straight line
    (linear interpolation by the data provider);
  * plausibility: values outside the valid range (dropped by datasets.py)
    and stations whose readings never change.
A dataset whose values were gap-filled by the provider would favour
interpolation, so it should not be used, or only after removing the
filled stretches.
"""
import sys

import numpy as np
import pandas as pd

from datasets import DATASETS, load_table


def runs_of(mask):
    """Lengths of runs of True in a boolean array."""
    m = np.concatenate([[0], mask.astype(int), [0]])
    d = np.diff(m)
    return np.nonzero(d == -1)[0] - np.nonzero(d == 1)[0]


def audit(name):
    cfg = DATASETS[name]
    df = load_table(name)
    print(f"# Audit of `{name}`  ({cfg['path']})\n")
    print(f"- stations: {df.station.nunique()}, rows: {len(df)}, "
          f"period: {df.time.min()} to {df.time.max()}")
    steps = df.groupby("station").time.diff().dropna()
    vc = steps.value_counts(normalize=True)
    print(f"- time resolution: {vc.index[0]} ({100 * vc.iloc[0]:.1f}% of steps); "
          f"other steps {100 * (1 - vc.iloc[0]):.1f}%")
    loc = df.groupby("station")[["lat", "lon"]].nunique()
    print(f"- stations with a changing location: {(loc.max(axis=1) > 1).sum()}\n")
    hours = pd.date_range(df.time.min().floor("h"), df.time.max().floor("h"), freq="h")
    print("| Variable | Coverage | Longest gap (h) | Repeats >=3 (%) | Straight runs >=4 (%) | Constant stations |")
    print("|---|---|---|---|---|---|")
    for v in cfg["variables"]:
        cov, longest, rep, lin, const = [], 0, 0, 0, 0
        n_tot = 0
        for s, g in df.groupby("station"):
            x = g.set_index("time")[v].reindex(hours).to_numpy(float)
            ok = np.isfinite(x)
            cov.append(ok.mean())
            r = runs_of(~ok)
            longest = max(longest, r.max() if len(r) else 0)
            if ok.sum() > 1 and np.nanstd(x) == 0:
                const += 1
            d1 = np.diff(x)
            same = (d1 == 0)
            rr = runs_of(same)
            rep += rr[rr >= 2].sum() + len(rr[rr >= 2])         # values in runs of >= 3 equal
            d2 = np.abs(np.diff(d1))
            line = (d2 < 1e-9) & (np.abs(d1[1:]) > 0)
            rl = runs_of(line)
            lin += rl[rl >= 2].sum() + 2 * len(rl[rl >= 2])     # values in runs of >= 4 on a line
            n_tot += ok.sum()
        print(f"| {v} | {100 * np.mean(cov):.1f}% (min {100 * np.min(cov):.1f}%) | {longest} | "
              f"{100 * rep / max(n_tot, 1):.2f} | {100 * lin / max(n_tot, 1):.2f} | {const} |")


if __name__ == "__main__":
    audit(sys.argv[1] if len(sys.argv) > 1 else "seoul")
