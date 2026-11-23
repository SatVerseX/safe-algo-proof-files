"""SAFE: Station-Aware Fusion of Temporal and Spatial Estimates.

Algorithm 1 (SAFE) and Algorithm 2 (computing tau and delta) of the paper.
Parameters (Table III): k = 4, alpha = 0.5 (from KNN-ST), tau and delta from
the data, rho = 0.15 fixed.
"""
import numpy as np

from knn_st import StationIndex, knn_st_estimate


# ---------------------------------------------------------------------------
# Algorithm 2: time scale tau and space scale delta from the known readings
# ---------------------------------------------------------------------------
def compute_tau(index, max_lag=168):
    """tau = min{h >= 1 : r(h) <= 0.5}  (eq. 6), r(h) averaged over stations.

    r(h) (eq. 5) is computed per station on its hourly series, using only
    hours whose required values are known. Numerator and denominator are
    averaged over the number of terms they contain, so that r(h) is not
    shrunk by the loss probability (with no missing data this is exactly
    eq. 5)."""
    series = []
    for s in index.stations:
        h = index.hours[s].astype(int)
        u = np.full(int(h.max()) + 1, np.nan)
        u[h] = index.v[s]
        c = u - np.nanmean(u)
        var = np.nanmean(c * c)
        if var > 0:
            series.append((c, var))

    def r(lag):
        vals = []
        for c, var in series:
            if lag >= len(c):
                continue
            p = c[:-lag] * c[lag:]
            p = p[np.isfinite(p)]
            if len(p):
                vals.append(p.mean() / var)
        return np.mean(vals) if vals else 0.0

    h = 1
    while r(h) > 0.5 and h < max_lag:
        h += 1
    return h


def compute_delta(index):
    """delta = median pairwise spatial distance between stations (eq. 8)."""
    p = index.station_locations()
    i, j = np.triu_indices(len(p), k=1)
    return float(np.median(np.sqrt(((p[i] - p[j]) ** 2).sum(axis=1))))


# ---------------------------------------------------------------------------
# Temporal path (Section III-C) and its confidence (eq. 4)
# ---------------------------------------------------------------------------
def temporal_estimate(index, q_sid, q_hours, tau):
    """Linear interpolation between the station's last known reading strictly
    before t and first known reading strictly after t. Returns (v_T, c_T);
    c_T = 0 when either bounding reading does not exist (no extrapolation)."""
    m = len(q_hours)
    vT = np.zeros(m)
    cT = np.zeros(m)
    for s in np.unique(q_sid):
        qi = np.where(q_sid == s)[0]
        if s not in index.hours:
            continue
        H, V = index.hours[s], index.v[s]
        qh = q_hours[qi]
        b = np.searchsorted(H, qh, side="left") - 1      # last strictly before
        a = np.searchsorted(H, qh, side="right")          # first strictly after
        ok = (b >= 0) & (a < len(H))
        if not ok.any():
            continue
        bi, ai, t = b[ok], a[ok], qh[ok]
        tb, ta, vb, va = H[bi], H[ai], V[bi], V[ai]
        g = ta - tb                                       # gap in hours
        w = (t - tb) / g
        vT[qi[ok]] = (1 - w) * vb + w * va                # eq. 3
        cT[qi[ok]] = 1.0 / (1.0 + g / tau)                # eq. 4
    return vT, cT


# ---------------------------------------------------------------------------
# Algorithm 1: SAFE
# ---------------------------------------------------------------------------
def safe_estimate(known, missing, k=4, alpha=0.5, rho=0.15,
                  tau=None, delta=None, max_lag=168, index=None):
    """Estimate every missing reading. `known` and `missing` are
    data.Readings (missing.v is not used). Returns (v_hat, info)."""
    if index is None:
        index = StationIndex(known)
    if tau is None:
        tau = compute_tau(index, max_lag)
    if delta is None:
        delta = compute_delta(index)

    vT, cT = temporal_estimate(index, missing.sid, missing.hours, tau)   # lines 3-11
    vS, D = knn_st_estimate(index, missing.xy, missing.t, k, alpha)      # lines 12-21
    cS = 1.0 / (1.0 + D.mean(axis=1) / delta)                            # line 22, eq. 7

    lam = cT / (cT + cS)                                                 # eq. 9
    fallback = lam < rho
    v_hat = np.where(fallback, vS, lam * vT + (1 - lam) * vS)            # eq. 10

    info = {"tau": tau, "delta": delta,
            "fallback_frac": float(fallback.mean()),
            "v_knn_st": vS}
    return v_hat, info
