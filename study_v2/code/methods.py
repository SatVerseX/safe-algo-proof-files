"""Missing-data inference methods on an hourly station grid.

All methods take
    K      (T, S) known values, NaN where a value is not known
    rows, cols   the cells to estimate
and return one estimate per cell.

  knn_st        KNN-ST of Marchang and Tripathi (2021): k nearest known
                readings under d_ST = alpha*d_S + (1-alpha)*d_T, inverse-
                distance weighting. Source settings: k = 4, alpha = 0.5,
                latitude, longitude and time min-max scaled to [0, 1].
  knn_t         KNN-T: the same with alpha = 0 (time only).
  interpolation per-station linear interpolation in time; constant
                extrapolation at the ends of a station's record.
  cs            compressive sensing (Zhu et al. 2013) as low-rank matrix
                completion of the hours x stations matrix by alternating
                least squares; the rank is chosen on held-out known cells.
  proposed      SAFE (see proposed_estimate).
"""
import numpy as np

# ============================================================ geometry
def scaled_xy(lon, lat):
    """Longitude and latitude min-max scaled to [0, 1] (as in KNN-ST)."""
    def s(a):
        r = a.max() - a.min()
        return (a - a.min()) / r if r > 0 else np.zeros_like(a)
    return np.column_stack([s(lon), s(lat)])


def station_distances(xy):
    return np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(axis=2))


def median_station_distance(xy):
    """delta: median distance between two stations."""
    D = station_distances(xy)
    i, j = np.triu_indices(len(xy), k=1)
    return float(np.median(D[i, j])) if len(i) else 1.0


def time_scale(K, max_lag=168):
    """tau: smallest lag (hours) at which the autocorrelation of the known
    hourly readings falls to 0.5. Each station's readings are standardised
    by its own mean and variance; the lagged products of all stations are
    then pooled, so that r(h) uses every available pair and is not made
    noisy (and tau biased low) by stations with few pairs at high loss."""
    Z = (K - np.nanmean(K, axis=0)) / np.nanstd(K, axis=0)
    Z = Z[:, np.isfinite(Z).any(axis=0)]
    if Z.shape[1] == 0:
        return 1
    for h in range(1, min(max_lag, len(K) - 1) + 1):
        p = Z[:-h] * Z[h:]
        n = np.isfinite(p).sum()
        if n == 0 or np.nansum(p) / n <= 0.5:
            return h
    return max_lag


# ============================================================ KNN-ST
def knn_search(K, xy, theta, alpha, k, rows, cols, exclude_self=False, chunk=20000):
    """Exact k nearest known readings of each query cell under
        d = alpha * |xy_q - xy_j| + (1 - alpha) * theta * |h_q - h_j|.
    Stations are fixed, so for one station the k nearest readings are its
    k nearest readings in time; they lie in a window around the binary-
    search position. Returns (values (M,k), distances (M,k))."""
    S = K.shape[1]
    times = [np.nonzero(np.isfinite(K[:, j]))[0] for j in range(S)]
    vals = [K[t, j] for j, t in enumerate(times)]
    DS = station_distances(xy)
    w = k + 1 if exclude_self else k
    offs = np.arange(-w, w + 1)
    M = len(rows)
    Vout = np.full((M, k), np.nan)
    Dout = np.full((M, k), np.inf)
    for lo in range(0, M, chunk):
        hi = min(lo + chunk, M)
        qr, qc = rows[lo:hi], cols[lo:hi]
        all_d, all_v, all_key = [], [], []
        for j in range(S):
            T, V = times[j], vals[j]
            if len(T) == 0:
                continue
            pos = np.searchsorted(T, qr)
            idx = pos[:, None] + offs[None, :]
            valid = (idx >= 0) & (idx < len(T))
            idc = np.clip(idx, 0, len(T) - 1)
            dt = np.abs(T[idc] - qr[:, None]).astype(float)
            d = alpha * DS[qc, j][:, None] + (1 - alpha) * theta * dt
            if exclude_self:
                valid &= ~((qc[:, None] == j) & (T[idc] == qr[:, None]))
            d[~valid] = np.inf
            all_d.append(d)
            all_v.append(V[idc])
            # ties in d (e.g. alpha = 0: every station at the same hour has d = 0) are
            # broken by spatial distance, then by time difference, never arbitrarily
            all_key.append(d + 1e-9 * DS[qc, j][:, None] + 1e-12 * dt)
        D = np.concatenate(all_d, axis=1)
        Vv = np.concatenate(all_v, axis=1)
        KEY = np.concatenate(all_key, axis=1)
        kk = min(k, D.shape[1])
        part = np.argpartition(KEY, kk - 1, axis=1)[:, :kk]
        Dk = np.take_along_axis(D, part, axis=1)
        Vk = np.take_along_axis(Vv, part, axis=1)
        o = np.argsort(np.take_along_axis(KEY, part, axis=1), axis=1)
        Dout[lo:hi, :kk] = np.take_along_axis(Dk, o, axis=1)
        Vout[lo:hi, :kk] = np.take_along_axis(Vk, o, axis=1)
    return Vout, Dout


def idw(V, D):
    """Inverse-distance weighting. Neighbours at distance 0 coincide with the query:
    the estimate is then their mean (one such neighbour: its value)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        W = np.where(np.isfinite(D), 1.0 / D, 0.0)
        zero = D == 0
        est = (W * np.nan_to_num(V)).sum(axis=1) / W.sum(axis=1)
    hz = zero.any(axis=1)
    if hz.any():
        z = zero[hz]
        est[hz] = (np.where(z, np.nan_to_num(V[hz]), 0.0)).sum(axis=1) / z.sum(axis=1)
    return est


def knn_st(K, lon, lat, rows, cols, k=4, alpha=0.5):
    """KNN-ST with the source settings: coordinates and time in [0, 1]."""
    theta = 1.0 / max(len(K) - 1, 1)
    V, D = knn_search(K, scaled_xy(lon, lat), theta, alpha, k, rows, cols)
    return idw(V, D)


def knn_t(K, lon, lat, rows, cols, k=4):
    return knn_st(K, lon, lat, rows, cols, k=k, alpha=0.0)


# ============================================================ interpolation
def bounds(K):
    """For every cell: index of the last known reading strictly before and
    the first known reading strictly after, in the same station (-1 / T if
    none); also the inclusive versions used to interpolate a whole column."""
    T = len(K)
    known = np.isfinite(K)
    ar = np.arange(T)[:, None]
    prev_incl = np.maximum.accumulate(np.where(known, ar, -1), axis=0)
    next_incl = np.minimum.accumulate(np.where(known, ar, T)[::-1], axis=0)[::-1]
    prev = np.vstack([np.full((1, K.shape[1]), -1), prev_incl[:-1]])
    nxt = np.vstack([next_incl[1:], np.full((1, K.shape[1]), T)])
    return prev, nxt, prev_incl, next_incl


def _interp_at(K, b, a, t, c):
    """Linear interpolation at (t, c) between rows b and a of column c;
    constant extrapolation when one side is missing; NaN when both are."""
    T = len(K)
    hb, ha = b >= 0, a < T
    vb = np.where(hb, K[np.clip(b, 0, T - 1), c], np.nan)
    va = np.where(ha, K[np.clip(a, 0, T - 1), c], np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        w = (t - b) / (a - b)
    both = hb & ha
    v = np.where(both, (1 - w) * vb + w * va, np.where(hb, vb, va))
    gap = np.where(both, a - b, np.inf)
    return v, gap, hb, ha


def full_interpolation(K):
    """Every column of K filled by linear interpolation (constant at the ends)."""
    _, _, pi, ni = bounds(K)
    T, S = K.shape
    t = np.repeat(np.arange(T), S)
    c = np.tile(np.arange(S), T)
    v, _, _, _ = _interp_at(K, pi.ravel(), ni.ravel(), t, c)
    F = v.reshape(T, S)
    F[np.isfinite(K)] = K[np.isfinite(K)]
    return F


def interpolation(K, rows, cols):
    """Interpolation baseline. A station with no known reading at all gets
    the mean of the known readings at that hour (or the overall mean)."""
    prev, nxt, _, _ = bounds(K)
    v, _, _, _ = _interp_at(K, prev[rows, cols], nxt[rows, cols], rows, cols)
    bad = ~np.isfinite(v)
    if bad.any():
        with np.errstate(all="ignore"):
            rowmean = np.nanmean(K, axis=1)
        v[bad] = rowmean[rows[bad]]
        v[~np.isfinite(v)] = np.nanmean(K)
    return v


# ============================================================ compressive sensing
def _masked_ls(A, Y, W, lam):
    r = A.shape[1]
    G = np.einsum("mr,mc,ms->crs", A, W, A) + 2.0 * lam * np.eye(r)
    h = np.einsum("mr,mc->cr", A, W * Y)
    return np.linalg.solve(G, h[..., None])[..., 0].T


def _als(M, W, r, lam, iters, seed):
    rng = np.random.default_rng(seed)
    L = rng.standard_normal((M.shape[0], r))
    best, best_v = None, np.inf
    for _ in range(iters):
        S = _masked_ls(L, M, W, lam)
        L = _masked_ls(S.T, M.T, W.T, lam).T
        X = L @ S
        v = np.sum((W * X - M) ** 2) + lam * (np.sum(L ** 2) + np.sum(S ** 2))
        if v < best_v:
            best_v, best = v, X
    return best


def cs(K, rows, cols, ranks=(2, 5, 10), lam=1.0, iters=100, seed=0, holdout=0.1):
    """Low-rank completion of the hours x stations matrix (ALS, as in Zhu et
    al. 2013). Values are divided by their mean before the fit so that the
    regularisation has the same effect for every variable. The rank is the
    one with the lowest error on a random 10% of the known cells; the final
    fit uses all known cells."""
    W = np.isfinite(K).astype(float)
    scale = np.nanmean(np.abs(K)) or 1.0
    M = np.nan_to_num(K) / scale
    r_best = ranks[0]
    if len(ranks) > 1:
        rng = np.random.default_rng(seed + 7919)
        hold = (rng.random(K.shape) < holdout) & (W > 0)
        Wt = W * ~hold
        errs = []
        for r in ranks:
            X = _als(M * Wt, Wt, r, lam, iters, seed)
            errs.append(np.abs(X[hold] - M[hold]).sum())
        r_best = ranks[int(np.argmin(errs))]
    X = _als(M, W, r_best, lam, iters, seed) * scale
    return X[rows, cols], r_best


# ============================================================ proposed: SAFE
GAP_BINS = [2, 4, 8, 16, 48, np.inf]          # upper edges (hours); last bin = longer gaps
ALPHAS = [0.0, 0.25, 0.5, 0.75, 0.9, 0.97, 0.99, 1.0]   # denser near 1: time can dominate when tau is short
GAMMAS = [0.0, 0.25, 0.5, 0.75, 1.0]
BETAS = np.linspace(0, 1, 11)


def gap_bin(gap, has_b, has_a):
    """Bin index of a gap; len(GAP_BINS) = one-sided (edge) case."""
    b = np.searchsorted(GAP_BINS, gap, side="left")
    return np.where(has_b & has_a, b, len(GAP_BINS))


def _paths(K, F, xy, sigma, order, tau, delta, alpha, k, m, rows, cols, loo):
    """Temporal estimate, neighbour residual and spatial estimate for cells.
    With loo=True the cells are known readings and each is left out of its
    own estimate (its station's bounds are strict, it is not its own
    neighbour, and residuals come from other stations)."""
    T, S = K.shape
    prev, nxt, _, _ = bounds(K)
    b, a = prev[rows, cols], nxt[rows, cols]
    vT, gap, hb, ha = _interp_at(K, b, a, rows, cols)

    # residual of every other station known at hour t, relative to the same
    # straight line (or the same last/next value) as the target's gap
    bc, ac = np.clip(b, 0, T - 1), np.clip(a, 0, T - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        w = np.where(hb & ha, (rows - b) / (a - b), np.where(hb, 0.0, 1.0))
    base = (1 - w)[:, None] * F[bc] + w[:, None] * F[ac]        # (M, S)
    R = K[rows] - base                                          # NaN if not known at t
    R[np.arange(len(rows)), cols] = np.nan                      # never the own station
    R *= (sigma[cols][:, None] / sigma[None, :])                # amplitude of target station
    Ro = np.take_along_axis(R, order[cols], axis=1)             # nearest stations first
    Do = np.take_along_axis(station_distances(xy)[cols], order[cols], axis=1)
    fin = np.isfinite(Ro)
    use = fin & (np.cumsum(fin, axis=1) <= m)
    Wr = np.where(use, 1.0 / (Do / delta + 1e-6), 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        res = (Wr * np.nan_to_num(Ro)).sum(axis=1) / Wr.sum(axis=1)
    res = np.where(np.isfinite(res), res, 0.0)

    vS = {}
    for al in (alpha if isinstance(alpha, (list, tuple)) else [alpha]):
        V, D = knn_search(K, xy / delta, 1.0 / tau, al, k, rows, cols, exclude_self=loo)
        vS[al] = idw(V, D)
    return vT, res, gap_bin(gap, hb, ha), np.isfinite(vT), vS


def proposed_estimate(K, lon, lat, rows, cols, k=4, m=4, n_val=4000, seed=0, max_lag=168,
                      gammas=GAMMAS, betas=BETAS, per_bin=True):
    """SAFE: Loss-Adaptive, Validated Interpolation with Spatial residuals.

    1. Scales from the known data: tau (time, hours) and delta (space).
    2. Three estimates for each cell:
         v_T  same-station linear interpolation across the gap,
         r    spatially weighted residual of the m nearest stations known at
              the same hour, measured against the same gap line,
         v_S  KNN-ST with distances in units of delta and tau.
    3. Validation on known readings only: n_val known readings are left
       out one at a time. Under random loss, the gap around a left-out
       known reading has the same distribution as the gap around a missing
       reading, so the left-out errors reflect the current loss rate. On
       them we choose alpha (KNN-ST), gamma (residual weight) and, for
       every gap-length bin, the share beta of the temporal path.
    4. v_hat = beta_bin * (v_T + gamma * r) + (1 - beta_bin) * v_S;
       v_hat = v_S where the station has no known reading at all.
    Ablations: gammas=[0] (no residual), betas=[1] (no KNN-ST path),
    per_bin=False (one beta for every gap length).
    """
    T, S = K.shape
    xy = scaled_xy(lon, lat)
    delta = median_station_distance(xy)
    tau = time_scale(K, max_lag)
    F = full_interpolation(K)
    sigma = np.nanstd(K, axis=0)
    sigma = np.where(np.isfinite(sigma) & (sigma > 0), sigma, np.nanmean(sigma[sigma > 0]) if (sigma > 0).any() else 1.0)
    DS = station_distances(xy)
    order = np.argsort(DS + np.eye(S) * 1e9, axis=1)[:, :S]

    # ---- validation (leave-one-out on a sample of known readings)
    kr, kc = np.nonzero(np.isfinite(K))
    rng = np.random.default_rng(seed + 104729)
    pick = rng.choice(len(kr), size=min(n_val, len(kr)), replace=False)
    vr, vc = kr[pick], kc[pick]
    truth = K[vr, vc]
    vT, res, bins, okT, vS = _paths(K, F, xy, sigma, order, tau, delta, ALPHAS, k, m, vr, vc, loo=True)
    err_alpha = [np.abs(vS[al] - truth).sum() for al in ALPHAS]
    alpha = ALPHAS[int(np.argmin(err_alpha))]
    s_est = vS[alpha]

    nb = len(GAP_BINS) + 1
    best = None
    for g in gammas:
        tr = np.where(okT, vT + g * res, s_est)
        beta = np.zeros(nb)
        total = 0.0
        # pooled beta for bins with few samples
        sel = okT
        pooled = betas[int(np.argmin([np.abs(be * tr[sel] + (1 - be) * s_est[sel] - truth[sel]).sum()
                                      for be in betas]))] if sel.any() else betas[0]
        for bi in range(nb):
            sel = okT & (bins == bi)
            if per_bin and sel.sum() >= 30:
                e = [np.abs(be * tr[sel] + (1 - be) * s_est[sel] - truth[sel]).sum() for be in betas]
                beta[bi] = betas[int(np.argmin(e))]
            else:
                beta[bi] = pooled
            total += np.abs(beta[bi] * tr[sel] + (1 - beta[bi]) * s_est[sel] - truth[sel]).sum()
        total += np.abs(s_est[~okT] - truth[~okT]).sum()
        if best is None or total < best[0]:
            best = (total, g, beta)
    _, gamma, beta = best

    # ---- estimation of the missing readings
    vT, res, bins, okT, vS = _paths(K, F, xy, sigma, order, tau, delta, alpha, k, m, rows, cols, loo=False)
    s_est = vS[alpha]
    bt = beta[bins]
    est = np.where(okT, bt * (vT + gamma * res) + (1 - bt) * s_est, s_est)
    info = dict(tau=tau, delta=delta, alpha=alpha, gamma=gamma,
                beta=";".join(f"{x:.1f}" for x in beta),
                val_ne=float(best[0] / np.abs(truth).sum()))
    return est, info
