"""Tables, figures, paired tests and the numbers quoted in the paper.

    python analyze.py            # every dataset with results/<name>/runs.csv

Writes  ../paper/tables/*.tex, ../paper/figures/*.pdf, ../paper/numbers.tex
and     ../results/summary_<dataset>.csv
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

warnings.filterwarnings("ignore", category=FutureWarning)

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
PAPER = os.path.join(HERE, "..", "paper")
TAB, FIG = os.path.join(PAPER, "tables"), os.path.join(PAPER, "figures")
BASELINES = ["KNN-ST", "KNN-T", "CS", "Interp"]
BEST_OF = ["KNN-ST", "KNN-ST-V", "CS", "Interp"]     # the best baseline is the best of these
MAIN = BEST_OF + ["SAFE"]
ABL = ["Interp", "SAFE-noKNN", "SAFE-noRes", "SAFE-oneBeta", "SAFE"]
SPAN_ORDER = ["2w", "1m", "3m", "8m", "1y"]
SPAN_NAME = {"2w": "2 weeks", "1m": "1 month", "3m": "3 months", "8m": "8 months", "1y": "1 year"}
DS_NAME = {"seoul": "Seoul", "mumbai": "Mumbai", "delhi": "Delhi"}
VAR_TEX = {"NO2": "NO$_2$", "O3": "O$_3$"}
# Figures must read in black-and-white print: every method has its own line style AND
# marker, so colour is only a third cue. SAFE is the strongest mark (black, solid, filled).
# Colours: first three slots of the validated categorical palette (all-pairs CVD-safe),
# a neutral gray for CS and black for SAFE.
COLORS = {"Interp": "#2a78d6", "KNN-ST": "#eb6834", "KNN-ST-V": "#b04a1f", "KNN-T": "#1baf7a", "CS": "#7a7974", "SAFE": "#0b0b0b"}
MARK = {"Interp": "^", "KNN-ST": "s", "KNN-ST-V": "D", "KNN-T": "v", "CS": "x", "SAFE": "o"}
LS = {"Interp": (0, (4, 2)), "KNN-ST": (0, (5, 1.5, 1, 1.5)), "KNN-ST-V": (0, (2, 1.5)), "KNN-T": (0, (1, 1.2)),
      "CS": (0, (8, 2.5)), "SAFE": "-"}
LABEL = {"Interp": "Interpolation", "KNN-ST": "KNN-ST", "KNN-ST-V": "KNN-ST (validated)", "KNN-T": "KNN-T", "CS": "CS", "SAFE": "SAFE (ours)"}
ORDER = ["SAFE", "Interp", "KNN-ST-V", "KNN-ST", "KNN-T", "CS"]          # legend order: ours first


def style(m):
    """Line/marker style of a method: open markers for baselines, filled for SAFE."""
    ours = m == "SAFE"
    return dict(color=COLORS[m], marker=MARK[m], linestyle=LS[m], lw=1.8 if ours else 1.0,
                ms=4.2 if ours else 4.0, mew=1.0,
                mfc=COLORS[m] if ours or MARK[m] == "x" else "white", zorder=5 if ours else 3,
                label=LABEL[m])


# loss levels (sequential: light -> dark gray-blue, plus distinct markers and line styles)
LOSS_STYLE = {0.4: dict(color="#9ab0c8", marker="o", linestyle=(0, (1, 1.2))),
              0.6: dict(color="#6a87a8", marker="s", linestyle=(0, (4, 2))),
              0.8: dict(color="#3d5f86", marker="^", linestyle=(0, (5, 1.5, 1, 1.5))),
              0.9: dict(color="#0b0b0b", marker="D", linestyle="-")}
END = "\n\\bottomrule\n"     # \input followed by \bottomrule fails inside a tabular, so the file ends the table
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6,
                     "pdf.fonttype": 42, "legend.frameon": False})


def load():
    runs = []
    for f in glob.glob(os.path.join(RES, "*", "runs*.csv")):
        runs.append(pd.read_csv(f))
    r = pd.concat(runs, ignore_index=True)
    r["loss"] = r["loss"].round(2)
    r["method"] = r["method"].str.replace("LAVIS", "SAFE", regex=False)   # runs made before the rename
    return r


def paired(r):
    """Per configuration: mean NE of every method, best baseline, and the
    paired Wilcoxon test of SAFE against the best of KNN-ST, CS, Interp."""
    key = ["dataset", "variable", "span", "loss"]
    P = r.pivot_table(index=key + ["seed"], columns="method", values="ne").reset_index()
    rows = []
    for k, g in P.groupby(key):
        means = {m: g[m].mean() for m in r.method.unique() if m in g}
        best = min(BEST_OF, key=lambda m: means[m])
        d = g["SAFE"].to_numpy() - g[best].to_numpy()
        p = wilcoxon(d).pvalue if np.any(d != 0) and len(d) >= 5 else 1.0
        rows.append(dict(zip(key, k), best_baseline=best, best_ne=means[best], safe_ne=means["SAFE"],
                         red_pct=100 * (1 - means["SAFE"] / means[best]), p=p,
                         wins=int((d < 0).sum()), n=len(d), **{f"ne_{m}": v for m, v in means.items()}))
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out.p.to_numpy())
    return out


def holm(p):
    """Holm-Bonferroni adjusted p-values (family = all configurations)."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def fmt_var(v):
    return VAR_TEX.get(v, v)


def table_by_loss(r, C):
    """Mean NE over spans and seeds per dataset, variable and loss."""
    lines = []
    g = r[r.method.isin(MAIN + ["KNN-T"])].groupby(["dataset", "variable", "loss", "method"])["ne"].mean().unstack()
    cols = ["KNN-ST", "KNN-ST-V", "KNN-T", "CS", "Interp", "SAFE"]
    groups = sorted(g.groupby(level=[0, 1]), key=lambda kv: (list(DS_NAME).index(kv[0][0]), kv[0][1]))
    for (ds, var), sub in groups:
        first = True
        for (_, _, loss), row in sub.iterrows():
            best = row[cols].min()
            cells = [(r"\textbf{%.4f}" if abs(row[c] - best) < 5e-5 else "%.4f") % row[c] for c in cols]
            c = C[(C.dataset == ds) & (C.variable == var) & (C.loss == loss)]
            won = int(((c.red_pct > 0) & (c.p < 0.05)).sum())
            lab = f"{DS_NAME[ds]} {fmt_var(var)}" if first else ""
            lines.append(f"{lab} & {loss:.1f} & " + " & ".join(cells) + f" & {won}/{len(c)}\\\\")
            first = False
        lines.append(r"\addlinespace[2pt]")
    open(os.path.join(TAB, "tab_by_loss.tex"), "w").write("\n".join(lines[:-1]) + END)


def table_success(C):
    """Success criterion per dataset and loss: configurations (variable x span) in which
    SAFE is significantly better / not significantly different / significantly worse
    than the best of KNN-ST, CS and interpolation (Wilcoxon, p < 0.05)."""
    lines = []
    for ds in [d for d in DS_NAME if d in C.dataset.unique()]:
        cells = []
        for loss in [0.4, 0.6, 0.8, 0.9]:
            c = C[(C.dataset == ds) & (C.loss == loss)]
            better = int(((c.red_pct > 0) & (c.p < 0.05)).sum())
            worse = int(((c.red_pct < 0) & (c.p < 0.05)).sum())
            cells.append(f"{better}/{len(c) - better - worse}/{worse}")
        n = int(len(C[C.dataset == ds]) / 4)
        lines.append(f"{DS_NAME[ds]} & {n} & " + " & ".join(cells) + r"\\")
    open(os.path.join(TAB, "tab_success.tex"), "w").write("\n".join(lines) + END)


def table_ablation(r):
    g = r[r.method.isin(ABL)].groupby(["dataset", "loss", "method"])["ne"].mean().unstack()
    lines = []
    rows_sorted = sorted(g.iterrows(), key=lambda kv: (list(DS_NAME).index(kv[0][0]), kv[0][1]))
    for (ds, loss), row in rows_sorted:
        best = row[ABL].min()
        cells = [(r"\textbf{%.4f}" if abs(row[c] - best) < 5e-5 else "%.4f") % row[c] for c in ABL]
        lines.append(f"{DS_NAME[ds]} & {loss:.1f} & " + " & ".join(cells) + r"\\")
    open(os.path.join(TAB, "tab_ablation.tex"), "w").write("\n".join(lines) + END)


def timing():
    """Run times from the benchmark under identical conditions (time_bench.py)."""
    return pd.read_csv(os.path.join(RES, "timing.csv"))


def table_time(r):
    g = timing().groupby(["dataset", "span", "method"]).time_s.median().unstack()
    lines = []
    for ds in [d for d in DS_NAME if d in g.index.get_level_values(0)]:
        for span in ["2w", "3m", "1y"]:          # shortest, middle, longest
            row = g.loc[(ds, span)]
            lines.append(f"{DS_NAME[ds]} & {SPAN_NAME[span]} & " +
                         " & ".join("%.3f" % row[m] for m in ["Interp", "KNN-T", "KNN-ST", "KNN-ST-V", "SAFE", "CS"]) + r"\\")
    open(os.path.join(TAB, "tab_time.tex"), "w").write(chr(10).join(lines) + END)


def _axes_style(ax):
    ax.grid(axis="y", color="#d9d9d6", lw=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _legend(fig, ax, ncol, y=1.0):
    h, l = ax.get_legend_handles_labels()
    order = [l.index(LABEL[m]) for m in ORDER if LABEL[m] in l]
    fig.legend([h[i] for i in order], [l[i] for i in order], loc="upper center", ncol=ncol,
               fontsize=7, handlelength=3.2, bbox_to_anchor=(0.5, y))


def panels_of(sub):
    keys = sub.groupby(["dataset", "variable"]).size().index.tolist()
    return sorted(keys, key=lambda k: (list(DS_NAME).index(k[0]), k[1]))


def fig_loss(r):
    """NE vs loss, one panel per dataset-variable, mean over spans (black-and-white safe)."""
    methods = ["CS", "KNN-T", "KNN-ST", "KNN-ST-V", "Interp", "SAFE"]
    sub = r[r.method.isin(methods)]
    panels = panels_of(sub)
    n = len(panels)
    cols = min(n, 4)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(7.16, 1.75 * rows + 0.3), squeeze=False)
    for ax, (ds, var) in zip(axes.ravel(), panels):
        d = sub[(sub.dataset == ds) & (sub.variable == var)]
        for m in methods:
            x = d[d.method == m].groupby("loss")["ne"]
            ax.errorbar(x.mean().index, x.mean().values, yerr=x.std().values, capsize=1.5,
                        elinewidth=0.6, **style(m))
        ax.set_title(f"{DS_NAME[ds]}, {VAR_TEX.get(var, var)}", fontsize=8)
        ax.set_xticks([0.4, 0.6, 0.8, 0.9])
        if ax in axes[-1] or (ax is axes.ravel()[n - 1]):
            ax.set_xlabel("Loss probability")
        ax.set_ylabel("NE")
        _axes_style(ax)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    for ax in axes.ravel()[max(0, n - cols):n]:
        ax.set_xlabel("Loss probability")
    _legend(fig, axes.ravel()[0], ncol=6)
    fig.tight_layout(rect=[0, 0, 1, 1 - 0.32 / (1.75 * rows + 0.3)])
    fig.savefig(os.path.join(FIG, "fig_ne_vs_loss.pdf"))
    plt.close(fig)


def fig_span(r):
    """NE vs data span at loss 0.4 and 0.9 (mean over variables), one row per dataset."""
    methods = ["CS", "KNN-ST", "KNN-ST-V", "Interp", "SAFE"]
    sub = r[r.method.isin(methods)]
    dss = [d for d in DS_NAME if d in sub.dataset.unique()]
    fig, axes = plt.subplots(len(dss), 2, figsize=(3.5, 1.55 * len(dss) + 0.5), squeeze=False)
    for i, ds in enumerate(dss):
        for j, loss in enumerate([0.4, 0.9]):
            ax = axes[i, j]
            d = sub[(sub.dataset == ds) & (sub.loss == loss)]
            for m in methods:
                y = d[d.method == m].groupby("span")["ne"].mean().reindex(SPAN_ORDER)
                ax.plot(range(5), y.values, **style(m))
            ax.set_xticks(range(5))
            ax.set_xticklabels(SPAN_ORDER)
            ax.set_title(f"{DS_NAME[ds]}, loss {loss}", fontsize=8)
            if i == len(dss) - 1:
                ax.set_xlabel("Data span")
            if j == 0:
                ax.set_ylabel("NE")
            _axes_style(ax)
    _legend(fig, axes[0, 0], ncol=2)
    fig.tight_layout(rect=[0, 0, 1, 1 - 0.45 / (1.55 * len(dss) + 0.35)])
    fig.savefig(os.path.join(FIG, "fig_ne_vs_span.pdf"))
    plt.close(fig)


def _draw_validation(ax, r):
    d = r[r.method == "SAFE"]
    lo, hi = 0, d[["val_ne", "ne"]].max().max() * 1.05
    ax.plot([lo, hi], [lo, hi], color="#52514e", lw=0.7, linestyle=(0, (3, 2)), zorder=1)
    for loss in [0.4, 0.6, 0.8, 0.9]:
        x = d[d.loss == loss]
        st = LOSS_STYLE[loss]
        ax.scatter(x.val_ne, x["ne"], s=9, marker=st["marker"], facecolors="none" if loss < 0.9 else st["color"],
                   edgecolors=st["color"], linewidths=0.6, label=f"loss {loss}", zorder=3)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("NE on left-out known readings (validation)")
    ax.set_ylabel("NE on deleted readings (test)")
    ax.legend(fontsize=6.5, loc="upper left")
    ax.set_title("(a) Validation error vs. test error", fontsize=8)
    _axes_style(ax)


def _draw_beta(ax, r):
    d = r[(r.method == "SAFE")].copy()
    B = np.array([[float(x) for x in s.split(";")] for s in d.beta])
    labels = ["2", "3-4", "5-8", "9-16", "17-48", ">48", "edge"]
    for loss in [0.4, 0.6, 0.8, 0.9]:
        m = (d.loss == loss).to_numpy()
        st = LOSS_STYLE[loss]
        ax.plot(range(7), B[m].mean(axis=0), color=st["color"], marker=st["marker"],
                linestyle=st["linestyle"], lw=1.4 if loss == 0.9 else 1.0, ms=4,
                mfc=st["color"] if loss == 0.9 else "white", mew=1.0, label=f"loss {loss}")
    ax.set_xticks(range(7))
    ax.set_xticklabels(labels)
    ax.set_xlabel("Gap length $g$ (hours)")
    ax.set_ylabel("Selected " + chr(36) + chr(92) + "beta_b" + chr(36) + " (mean)")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=6.5, ncol=2, loc="lower left", handlelength=3)
    ax.set_title("(b) Share of the temporal estimate per gap length", fontsize=8)
    _axes_style(ax)


def fig_valid_beta(r):
    """(a) validation NE vs test NE, (b) selected beta per gap bin: one figure, two panels."""
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.4, 4.9), gridspec_kw=dict(height_ratios=[1.15, 1]))
    _draw_validation(a1, r)
    _draw_beta(a2, r)
    fig.tight_layout(h_pad=1.2)
    fig.savefig(os.path.join(FIG, "fig_valid_beta.pdf"))
    plt.close(fig)


def neighbour_corr():
    """Median (over stations) correlation between a station's hour-to-hour changes and
    those of its nearest station, one year of data per dataset and variable. Cached."""
    path = os.path.join(RES, "neighbour_corr.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    import datasets as D
    import methods as Mth
    rows = []
    for ds in DS_NAME:
        df = D.load_table(ds)
        for var in D.DATASETS[ds]["variables"]:
            G = D.make_grid(df, var, "1y")
            dX = np.diff(G.X, axis=0)
            S = dX.shape[1]
            dist = Mth.station_distances(Mth.scaled_xy(G.lon, G.lat)) + np.eye(S) * 1e9
            cs = []
            for s in range(S):
                a, b = dX[:, s], dX[:, int(np.argmin(dist[s]))]
                ok = np.isfinite(a) & np.isfinite(b)
                if ok.sum() > 100 and a[ok].std() > 0 and b[ok].std() > 0:
                    cs.append(np.corrcoef(a[ok], b[ok])[0, 1])
            rows.append(dict(dataset=ds, variable=var, corr=float(np.median(cs))))
    out = pd.DataFrame(rows)
    out.to_csv(path, index=False)
    return out


def fig_corr(C):
    """SAFE's gain over the best baseline against the neighbour correlation."""
    nc = neighbour_corr()
    g = C.groupby(["dataset", "variable"], observed=True).red_pct.mean().reset_index()
    g = g.merge(nc, on=["dataset", "variable"])
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    ax.axhline(0, color="#52514e", lw=0.7, linestyle=(0, (3, 2)), zorder=1)
    mk = {"seoul": ("o", "#0b0b0b", "#0b0b0b"), "mumbai": ("s", "#0b0b0b", "white"),
          "delhi": ("^", "#0b0b0b", "#9aa6b5")}
    for ds in DS_NAME:
        d = g[g.dataset == ds]
        m, ec, fc = mk[ds]
        ax.scatter(d["corr"], d.red_pct, marker=m, s=34, edgecolors=ec, facecolors=fc,
                   linewidths=1.0, label=DS_NAME[ds], zorder=3)
        for _, row in d.iterrows():
            # Mumbai PM2.5, PM10 and NO2 sit on top of each other: one label for the cluster
            if ds == "mumbai" and row.variable in ("PM2.5", "NO2"):
                continue
            text = ("PM2.5, PM10, NO$_2$" if (ds == "mumbai" and row.variable == "PM10")
                    else VAR_TEX.get(row.variable, row.variable))
            off = {("mumbai", "PM10"): (10, -4), ("delhi", "pressure"): (7, -9),
                   ("seoul", "PM2.5"): (-6, 6)}.get((ds, row.variable), (6, -3))
            ax.annotate(text, (row["corr"], row.red_pct), textcoords="offset points", xytext=off,
                        fontsize=6.5, color="#3d4654")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-6, 42)
    ax.set_xlabel("Correlation of hourly changes with the nearest station")
    ax.set_ylabel("Error reduction of SAFE (%)")
    ax.legend(fontsize=6.5, loc="upper left", handletextpad=0.3)
    _axes_style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_corr.pdf"))
    plt.close(fig)
    from scipy.stats import spearmanr
    return spearmanr(g["corr"], g.red_pct)


UNITS = {("seoul", "PM2.5"): "$\mu$g/m$^3$", ("seoul", "PM10"): "$\mu$g/m$^3$", ("seoul", "NO2"): "ppb",
         ("mumbai", "PM2.5"): "$\mu$g/m$^3$", ("mumbai", "PM10"): "$\mu$g/m$^3$",
         ("mumbai", "NO2"): "$\mu$g/m$^3$", ("mumbai", "O3"): "$\mu$g/m$^3$",
         ("delhi", "temperature"): "$^\circ$C", ("delhi", "humidity"): "\%", ("delhi", "pressure"): "hPa"}


def truth_scale():
    """Mean |true value| of the deleted readings for every run, so that
    MAE = NE x mean|v| exactly (NE = sum|err| / sum|v|). Cached."""
    path = os.path.join(RES, "truth_scale.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    import datasets as D
    rows = []
    for ds in DS_NAME:
        df = D.load_table(ds)
        for var in D.DATASETS[ds]["variables"]:
            for span in SPAN_ORDER:
                G = D.make_grid(df, var, span)
                rr, cc = G.cells
                vals = G.X[rr, cc]
                for loss in [0.4, 0.6, 0.8, 0.9]:
                    for seed in range(10):
                        miss = D.random_loss(len(rr), loss, seed)
                        rows.append(dict(dataset=ds, variable=var, span=span, loss=loss, seed=seed,
                                         mean_abs=float(np.abs(vals[miss]).mean())))
    out = pd.DataFrame(rows)
    out.to_csv(path, index=False)
    return out


def table_mae(r):
    """MAE in physical units (mean over spans and seeds) at loss 0.4 and 0.9."""
    t = truth_scale()
    t["loss"] = t["loss"].round(2)
    x = r.merge(t, on=["dataset", "variable", "span", "loss", "seed"])
    x["mae"] = x["ne"] * x["mean_abs"]
    if "NO2" in x.variable.values:     # Seoul NO2 is in ppm: report ppb
        m = (x.dataset == "seoul") & (x.variable == "NO2")
        x.loc[m, "mae"] *= 1000
    g = x.groupby(["dataset", "variable", "loss", "method"])["mae"].mean().unstack()
    lines = []
    for ds in DS_NAME:
        for var in sorted(g.loc[ds].index.get_level_values(0).unique()):
            cells = []
            for loss in [0.4, 0.9]:
                row = g.loc[(ds, var, loss)]
                best = min(BEST_OF, key=lambda mm: row[mm])
                fmt = "%.2f" if row["SAFE"] < 10 else "%.1f"
                bold = (r"\textbf{" + fmt + "}") % row["SAFE"]
                cells += [fmt % row[best], bold if row["SAFE"] <= row[best] else fmt % row["SAFE"]]
            lines.append(f"{DS_NAME[ds]} {fmt_var(var)} & {UNITS[(ds, var)]} & " + " & ".join(cells) + r"\\")
    open(os.path.join(TAB, "tab_mae.tex"), "w").write("\n".join(lines) + END)


def numbers(r, C):
    L = []
    def nc(name, val):
        L.append(f"\\newcommand{{\\{name}}}{{{val}}}")
    nc("NUMconfigs", len(C))
    nc("NUMruns", int(C.n.sum()))
    nc("NUMbeatbest", int((C.red_pct > 0).sum()))
    nc("NUMsigbetter", int(((C.red_pct > 0) & (C.p < 0.05)).sum()))
    nc("NUMsigworse", int(((C.red_pct < 0) & (C.p < 0.05)).sum()))
    nc("NUMholmbetter", int(((C.red_pct > 0) & (C.p_holm < 0.05)).sum()))
    nc("NUMholmworse", int(((C.red_pct < 0) & (C.p_holm < 0.05)).sum()))
    nc("NUMnotsig", int(len(C) - ((C.p < 0.05)).sum()))
    # one test per dataset across its configurations (no multiple-testing problem):
    # Wilcoxon signed-rank on the per-configuration mean NE of SAFE vs the best baseline
    def sci(x):
        e = int(np.floor(np.log10(x)))
        return f"{x / 10 ** e:.0f}\\times 10^{{{e}}}"
    dd = C.safe_ne - C.best_ne
    nc("NUMacrossall", f"${sci(wilcoxon(dd).pvalue)}$")
    for ds, g in C.groupby("dataset"):
        d2 = g.safe_ne - g.best_ne
        nc(f"NUMacross{ds}", f"${sci(wilcoxon(d2).pvalue)}$")
        nc(f"NUMwin{ds}", f"{int((d2 < 0).sum())}/{len(d2)}")
    nc("NUMmeanred", f"{C.red_pct.mean():.1f}")
    nc("NUMmaxred", f"{C.red_pct.max():.1f}")
    nc("NUMminred", f"{C.red_pct.min():.1f}")
    for loss in [0.4, 0.6, 0.8, 0.9]:
        c = C[C.loss == loss]
        tag = {0.4: "A", 0.6: "B", 0.8: "C", 0.9: "D"}[loss]
        nc(f"NUMred{tag}", f"{c.red_pct.mean():.1f}")
        nc(f"NUMbeat{tag}", f"{int((c.red_pct > 0).sum())}/{len(c)}")
    t = r.groupby("method").time_s.median()
    # run-time ratios from the benchmark under identical conditions
    T = timing().pivot_table(index=["dataset", "span", "seed"], columns="method", values="time_s").reset_index()
    a = (T["SAFE"] / T["KNN-ST"])
    a1 = a[T.span == "1y"].groupby(T.dataset[T.span == "1y"]).median()
    b1 = (T["CS"] / T["SAFE"])[T.span == "1y"].groupby(T.dataset[T.span == "1y"]).median()
    nc("NUMtimeratio", f"{a.groupby(T.span).median().min():.1f}--{a.groupby(T.span).median().max():.1f}")
    nc("NUMtimeyear", f"{a1.min():.1f}--{a1.max():.1f}")
    nc("NUMcsratio", f"{b1.min():.0f}--{b1.max():.0f}")
    y = T[T.span == "1y"].groupby("dataset")[["SAFE", "CS"]].median()
    nc("NUMsafeyear", f"{y.SAFE.min():.1f}--{y.SAFE.max():.1f}")
    nc("NUMcsyear", f"{y.CS.min():.0f}--{y.CS.max():.0f}")
    v = r[r.method == "SAFE"]
    nc("NUMvalgap", f"{(v.val_ne - v['ne']).abs().mean():.4f}")
    nc("NUMvalcorr", f"{np.corrcoef(v.val_ne, v['ne'])[0, 1]:.3f}")
    al = v.alpha.value_counts(normalize=True)
    nc("NUMalphahalf", f"{100 * al.get(0.5, 0):.0f}")
    bb = C.best_baseline.value_counts()
    nc("NUMbestinterp", int(bb.get("Interp", 0)))
    nc("NUMbestknn", int(bb.get("KNN-ST", 0)))
    nc("NUMbestknnv", int(bb.get("KNN-ST-V", 0)))
    nc("NUMbestcs", int(bb.get("CS", 0)))
    nc("NUMdatasets", r.dataset.nunique())
    taus = v.groupby("variable").tau.median()
    parts = [f"{int(x)} ({fmt_var(k)})" for k, x in taus.items()]
    nc("NUMtaus", parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1])
    open(os.path.join(PAPER, "numbers.tex"), "w").write(
        "% generated by code/analyze.py -- do not edit by hand\n" + "\n".join(L) + "\n")
    print("\n".join(L))


def main():
    os.makedirs(TAB, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    r = load()
    C = paired(r)
    for ds, c in C.groupby("dataset"):
        c.to_csv(os.path.join(RES, f"summary_{ds}.csv"), index=False)
    table_by_loss(r, C)
    table_success(C)
    table_mae(r)
    table_ablation(r)
    table_time(r)
    fig_loss(r)
    fig_span(r)
    fig_valid_beta(r)
    rho = fig_corr(C)
    numbers(r, C)
    with open(os.path.join(PAPER, "numbers.tex"), "a") as fh:
        fh.write(f"\\newcommand{{\\NUMcorrrho}}{{{rho.statistic:.2f}}}\n"
                 f"\\newcommand{{\\NUMcorrp}}{{{'$<$ 0.001' if rho.pvalue < 0.001 else f'$=$ {rho.pvalue:.3f}'}}}\n")
    worst = C.sort_values("red_pct").head(8)
    print("\nWorst configurations for SAFE vs best baseline:")
    print(worst[["dataset", "variable", "span", "loss", "best_baseline", "best_ne", "safe_ne", "red_pct", "p"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
