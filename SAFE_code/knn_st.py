"""KNN-ST (Marchang & Tripathi, 2021): exact k nearest known readings under
the mixed distance  d_ST = alpha * d_S + (1 - alpha) * d_T   (eq. 1),
estimate by inverse-distance weighting (eq. 2).

Exact search, no voxel approximation: readings come from a fixed set of
stations, and for one station d_S is constant, so its k nearest readings
under d_ST are its k nearest readings in time. Those lie in a window of 2k
around the binary-search position. Taking that window for every station
and keeping the k smallest d_ST gives the exact k nearest neighbours.
Cost per missing reading: O(n_stations * (log N + k)).
"""
import numpy as np


class StationIndex:
    """Known readings grouped by station and sorted by time."""

    def __init__(self, known):
        self.known = known
        self.stations = np.unique(known.sid)
        # fixed stations (Seoul) -> fast exact search; mobile sensors
        # (taxis in the Temperature data) -> brute-force exact search
        self.fixed = all(np.ptp(known.xy[known.sid == s], axis=0).max() == 0
                         for s in self.stations)
        self.loc = {}      # sid -> scaled (x, y)  (mean location if mobile)
        self.t = {}        # sid -> sorted scaled times
        self.hours = {}    # sid -> sorted times in hours
        self.v = {}        # sid -> values in the same order
        for s in self.stations:
            m = known.sid == s
            order = np.argsort(known.hours[m], kind="stable")
            self.loc[s] = known.xy[m].mean(axis=0)
            self.t[s] = known.t[m][order]
            self.hours[s] = known.hours[m][order]
            self.v[s] = known.v[m][order]

    def station_locations(self):
        return np.array([self.loc[s] for s in self.stations])


def knn_st_estimate(index, q_xy, q_t, k=4, alpha=0.5, chunk=20000):
    """Return (v_S, D) where v_S is the KNN-ST estimate (M,) and
    D (M, k) are the mixed distances of the k neighbours (sorted)."""
    m = len(q_t)
    est = np.empty(m)
    dist_out = np.empty((m, k))
    offs = np.arange(-k, k)                      # window of 2k around position
    if not index.fixed:
        chunk = max(1, min(chunk, 2_000_000 // max(len(index.known), 1)))

    for lo in range(0, m, chunk):
        hi = min(lo + chunk, m)
        qxy, qt = q_xy[lo:hi], q_t[lo:hi]
        all_d, all_v = [], []
        if not index.fixed:                      # brute force, exact
            K = index.known
            ds = np.sqrt(((qxy[:, None, :] - K.xy[None, :, :]) ** 2).sum(axis=2))
            all_d.append(alpha * ds + (1 - alpha) * np.abs(qt[:, None] - K.t[None, :]))
            all_v.append(np.broadcast_to(K.v, all_d[0].shape))
        for s in (index.stations if index.fixed else []):
            T, V = index.t[s], index.v[s]
            n = len(T)
            ds = np.sqrt(((qxy - index.loc[s]) ** 2).sum(axis=1))      # (c,)
            pos = np.searchsorted(T, qt)                                # (c,)
            idx = pos[:, None] + offs[None, :]                          # (c, 2k)
            valid = (idx >= 0) & (idx < n)
            idx_c = np.clip(idx, 0, max(n - 1, 0))
            dt = np.abs(T[idx_c] - qt[:, None])
            d = alpha * ds[:, None] + (1 - alpha) * dt
            d[~valid] = np.inf
            all_d.append(d)
            all_v.append(V[idx_c])
        D = np.concatenate(all_d, axis=1)
        Vv = np.concatenate(all_v, axis=1)

        kk = min(k, D.shape[1])
        part = np.argpartition(D, kk - 1, axis=1)[:, :kk]
        Dk = np.take_along_axis(D, part, axis=1)
        Vk = np.take_along_axis(Vv, part, axis=1)
        order = np.argsort(Dk, axis=1)
        Dk = np.take_along_axis(Dk, order, axis=1)
        Vk = np.take_along_axis(Vk, order, axis=1)

        # IDW; if some D_j == 0 the estimate is y_j (first such neighbour)
        zero = Dk == 0
        has_zero = zero.any(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            w = 1.0 / Dk
            w[~np.isfinite(w)] = 0.0
            e = (w * Vk).sum(axis=1) / w.sum(axis=1)
        if has_zero.any():
            first = zero.argmax(axis=1)
            e[has_zero] = Vk[has_zero, first[has_zero]]

        est[lo:hi] = e
        dist_out[lo:hi, :kk] = Dk
    return est, dist_out
