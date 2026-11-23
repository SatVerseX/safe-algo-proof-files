"""Compressive sensing (CS) baseline: low-rank matrix completion by
alternating least squares (Zhu et al., IEEE TMC 2013), as used as the
baseline in the KNN-ST paper.

The readings form a matrix of hourly time slots (rows) x stations
(columns). Known cells hold the (mean) known value; every missing reading
is estimated by the completed matrix at its cell. Rank r = 5,
regularization lambda = 1 and 100 ALS iterations, as in the earlier
implementation. The ALS updates are the exact masked updates, solved for
all rows / columns at once (batched r x r systems).
"""
import numpy as np


def _masked_ls(A, Y, W, lam):
    """For every column c: x_c = (A^T W_c A + 2 lam I)^-1 A^T W_c Y_c."""
    r = A.shape[1]
    G = np.einsum("mr,mc,ms->crs", A, W, A) + 2.0 * lam * np.eye(r)
    h = np.einsum("mr,mc->cr", A, W * Y)
    return np.linalg.solve(G, h[..., None])[..., 0].T          # (r, n_cols)


def cs_complete(M, W, r=5, lam=1.0, iters=100, seed=0):
    rng = np.random.default_rng(seed)
    L = rng.standard_normal((M.shape[0], r))
    best, best_v = None, np.inf
    for _ in range(iters):
        S = _masked_ls(L, M, W, lam)                    # (r, n)
        L = _masked_ls(S.T, M.T, W.T, lam).T            # (m, r)
        X = L @ S
        v = np.sum((W * X - M) ** 2) + lam * (np.sum(L ** 2) + np.sum(S ** 2))
        if v < best_v:
            best_v, best = v, X
    return best


def cs_estimate(known, missing, r=5, lam=1.0, iters=100, seed=0):
    stations = np.unique(np.concatenate([known.sid, missing.sid]))
    col = {s: i for i, s in enumerate(stations)}
    n_rows = int(max(known.hours.max(), missing.hours.max())) + 1

    def cells(rd):
        return rd.hours.astype(int), np.array([col[s] for s in rd.sid])

    kr, kc = cells(known)
    M = np.zeros((n_rows, len(stations)))
    W = np.zeros_like(M)
    np.add.at(M, (kr, kc), known.v)
    np.add.at(W, (kr, kc), 1.0)
    M = np.divide(M, W, out=np.zeros_like(M), where=W > 0)
    W = (W > 0).astype(float)

    # scale by the mean known value so that lambda = 1 has the same effect
    # for every variable (NO2 is in ppm, about 0.03; PM in ug/m3, about 25)
    scale = np.abs(known.v).mean() or 1.0
    X = cs_complete(M / scale, W, r, lam, iters, seed) * scale
    mr, mc = cells(missing)
    return X[mr, mc]
