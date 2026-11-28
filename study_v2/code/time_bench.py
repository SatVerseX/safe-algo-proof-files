"""Run-time benchmark under identical conditions.

The accuracy runs were made with several processes in parallel, so their
times depend on the machine load at the time. Here every method is timed
alone, one after another, on the same data:
  one variable per dataset (Seoul PM2.5, Mumbai PM2.5, Delhi temperature),
  spans 2 weeks, 3 months and 1 year, loss 0.9, seeds 0-2.
Run it with nothing else running:   python time_bench.py   -> ../results/timing.csv
"""
import os
import time

import numpy as np
import pandas as pd

from datasets import load_table, make_grid, random_loss
from run import METHODS

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = [("seoul", "PM2.5"), ("mumbai", "PM2.5"), ("delhi", "temperature")]
NAMES = ["Interp", "KNN-T", "KNN-ST", "KNN-ST-V", "SAFE", "CS"]


def main():
    rows = []
    for ds, var in CASES:
        df = load_table(ds)
        for span in ["2w", "3m", "1y"]:
            G = make_grid(df, var, span)
            rr, cc = G.cells
            for seed in range(3):
                miss = random_loss(len(rr), 0.9, seed)
                K = G.X.copy()
                K[rr[miss], cc[miss]] = np.nan
                for name in NAMES:
                    t0 = time.perf_counter()
                    METHODS[name](K, G, rr[miss], cc[miss], seed)
                    rows.append(dict(dataset=ds, variable=var, span=span, seed=seed, method=name,
                                     time_s=time.perf_counter() - t0))
            print(ds, span, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(HERE, "..", "results", "timing.csv"), index=False)


if __name__ == "__main__":
    main()
