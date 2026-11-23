"""Figures and LaTeX tables for the revised paper.

    python make_figures.py --illustrations     # Fig. 1, Fig. 3 (no results needed)
    python make_figures.py                     # everything, from results/*.csv

Output: ../paper_revised/figures/*.pdf and ../paper_revised/tables/*.tex
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
PAPER = os.path.join(HERE, "..", "paper_revised")
FIG = os.path.join(PAPER, "figures")
TAB = os.path.join(PAPER, "tables")

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 8,
                     "legend.fontsize": 7, "lines.linewidth": 1.1, "lines.markersize": 4,
                     "axes.grid": True, "grid.alpha": 0.3, "savefig.bbox": "tight",
                     "pdf.fonttype": 42})
COL = {"KNN-ST": "b", "SAFE": "r", "CS": "g"}          # as in the original paper
HATCH = {"KNN-ST": "", "SAFE": "....", "CS": "**"}
MRK = {"KNN-ST": "x", "SAFE": "o", "CS": "s"}
LS = {"KNN-ST": "-", "SAFE": "--", "CS": "-."}
SPAN_LABEL = {"2w": "2 weeks", "1m": "1 month", "3m": "3 months", "8m": "8 months", "1y": "1 year"}
POLS = ["PM2.5", "PM10", "NO2"]
POL_TEX = {"PM2.5": "PM2.5", "PM10": "PM10", "NO2": r"NO$_2$"}
LOSSES = [0.4, 0.6, 0.8, 0.9]


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Illustrations
# ---------------------------------------------------------------------------
def fig_two_paths():
    """Readings used by the temporal and the spatial path (time-station view)."""
    fig, ax = plt.subplots(figsize=(3.4, 2.0))
    stations = ["$s$", "$s_1$", "$s_2$", "$s_3$"]
    dist = [0.0, 0.25, 0.30, 0.80]                   # scaled distance from s
    known = {0: [10, 16], 1: [8, 12, 15, 19], 2: [7, 12, 17], 3: [9, 12, 14, 18]}
    for y, ts in known.items():
        ax.scatter(ts, [y] * len(ts), c="0.65", s=14, zorder=2)
    tx = 12
    # verify the 4 nearest readings under d_ST (alpha = 0.5, 1 h = 0.02 scaled)
    cand = [(0.5 * dist[y] + 0.5 * 0.02 * abs(t - tx), y, t) for y, ts in known.items() for t in ts]
    nb = [(y, t) for _, y, t in sorted(cand)[:4]]
    assert sorted(nb) == sorted([(0, 10), (0, 16), (1, 12), (2, 12)]), nb
    ax.scatter([10, 16], [0, 0], marker="s", s=34, c=COL["KNN-ST"], zorder=4,
               label="temporal path ($t_b$, $t_a$)")
    ax.scatter([t for _, t in nb], [y for y, _ in nb], facecolors="none",
               edgecolors=COL["SAFE"], s=80, linewidths=1.2, zorder=5,
               label="spatial path ($k=4$ neighbors)")
    ax.scatter([tx], [0], marker="*", s=110, c="k", zorder=6, label="missing reading $x$")
    ax.annotate("", xy=(16, -0.35), xytext=(10, -0.35),
                arrowprops=dict(arrowstyle="<->", lw=0.8))
    ax.text(13, -0.62, "gap $g = t_a - t_b = 6$ h", ha="center", fontsize=7)
    ax.set_yticks(range(4))
    ax.set_yticklabels([f"{s}  ($d_S$={d:.2f})" for s, d in zip(stations, dist)])
    ax.set_xlabel("time $t$ (hours)")
    ax.set_ylim(-0.9, 3.5)
    ax.set_xlim(5, 21)
    ax.invert_yaxis()
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2, frameon=False)
    save(fig, "fig_two_paths.pdf")


def fig_confidence(tau=16, rho=0.15, cs=0.80):
    g = np.linspace(0, 168, 400)
    gstar = tau * ((1 - rho) / rho * cs - 1)
    fig, ax = plt.subplots(figsize=(3.3, 1.9))
    ax.plot(g, 1 / (1 + g / tau), "r--", label=r"$c_T = 1/(1+g/\tau)$")
    gd = np.arange(0, 169, 12)
    ax.plot(gd, 1 / (1 + gd / tau), "r.", ms=5)
    ax.axvline(gstar, color="k", ls="-.", lw=0.8, label=f"$g^* = {gstar:.0f}$ h (fallback beyond)")
    ax.plot([tau], [0.5], "o", mfc="none", mec="m", ms=7, label=rf"$g=\tau$: $c_T=0.5$")
    ax.set_xlabel("time gap $g$ (hours)")
    ax.set_ylabel("temporal confidence $c_T$")
    ax.set_xticks(range(0, 169, 24))
    ax.set_ylim(0, 1.03)
    ax.set_title(rf"Temporal Confidence [ $\tau$ = {tau} h ]")
    ax.legend(frameon=False)
    save(fig, "fig_confidence.pdf")


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
def load():
    runs = pd.read_csv(os.path.join(RES, "runs.csv"))
    cs = pd.read_csv(os.path.join(RES, "cs_seoul.csv"))
    temp = pd.read_csv(os.path.join(RES, "temperature.csv"))
    base = runs[runs.rho == 0.15].merge(cs, on=["pollutant", "span", "loss", "seed"])
    return runs, base, temp


def fig_ne_vs_loss(base, temp):
    fig, axs = plt.subplots(1, 4, figsize=(7.1, 2.15), sharey=False)
    panels = [(p, base[(base.pollutant == p) & (base.span == "1y")]) for p in POLS]
    panels.append(("Temperature", temp))
    for ax, (name, d) in zip(axs, panels):
        g = d.groupby("loss")
        for m, col in [("KNN-ST", "ne_knn_st"), ("SAFE", "ne_safe"), ("CS", "ne_cs")]:
            ax.errorbar(LOSSES, g[col].mean().values, yerr=g[col].std().values, color=COL[m],
                        marker=MRK[m], ls=LS[m], capsize=2, label=m)
        ax.set_title("KNN-ST vs. SAFE vs. CS\n[ parameter = %s ]" % {"PM2.5": "pm2.5", "PM10": "pm10", "NO2": "no2"}.get(name, "temperature"), fontsize=6.5)
        ax.set_xlabel("loss probability")
        ax.set_xticks(LOSSES)
        ax.set_ylim(bottom=0)
    for ax, lab in zip(axs, ["(a) PM2.5; one year", "(b) PM10; one year", r"(c) NO$_2$; one year", "(d) Temperature"]):
        ax.text(0.5, -0.36, lab, transform=ax.transAxes, ha="center", va="top", fontsize=7)
    axs[0].set_ylabel("normalized error")
    axs[3].legend(frameon=True, fontsize=6, loc="upper left")
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig_ne_vs_loss.pdf")


def fig_reduction_vs_span(base):
    fig, axs = plt.subplots(1, 2, figsize=(3.5, 1.8), sharey=True)
    spans = list(SPAN_LABEL)
    for ax, p_loss in zip(axs, [0.4, 0.9]):
        for pol, mk in zip(POLS, ["o", "s", "^"]):
            d = base[(base.pollutant == pol) & (base.loss == p_loss)].groupby("span", sort=False)
            red = 100 * (1 - d.ne_safe.mean() / d.ne_knn_st.mean())
            ax.plot(range(5), red.reindex(spans).values, marker=mk, label=POL_TEX[pol])
        ax.set_xticks(range(5))
        ax.set_xticklabels(["2w", "1m", "3m", "8m", "1y"])
        ax.set_title(f"loss probability = {p_loss}")
        ax.set_xlabel("data span")
        ax.set_ylim(0, 13)
    axs[0].set_ylabel("NE reduction over KNN-ST (%)")
    axs[1].legend(frameon=True, fontsize=6, loc="upper right")
    fig.tight_layout(w_pad=0.5)
    save(fig, "fig_reduction_vs_span.pdf")


def fig_time(base):
    d = base[(base.pollutant == "PM2.5") & (base.loss == 0.9)].groupby("span", sort=False)
    spans = list(SPAN_LABEL)
    fig, ax = plt.subplots(figsize=(3.4, 2.1))
    x = np.arange(5)
    top = 0
    for i, (m, col) in enumerate([("KNN-ST", "time_knn_st"), ("SAFE", "time_safe"), ("CS", "time_cs")]):
        vals = d[col].median().reindex(spans).values
        top = max(top, vals.max())
        bars = ax.bar(x + (i - 1) * 0.27, vals, 0.27, color=COL[m], hatch=HATCH[m], edgecolor="k", lw=0.3, label=m)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", va="bottom",
                    fontsize=4.8, rotation=90)
    ax.set_ylim(0, top * 1.28)
    ax.set_title("Execution Time [ parameter = pm2.5 ; loss probability = 0.9 ]", fontsize=6.5)
    ax.set_xticks(x)
    ax.set_xticklabels([SPAN_LABEL[s] for s in spans])
    ax.set_ylabel("execution time (s)")
    ax.set_xlabel("data span")
    ax.legend(frameon=False)
    save(fig, "fig_time.pdf")


def fig_rho(runs):
    fig, axs = plt.subplots(1, 2, figsize=(3.5, 2.3))
    d = runs[(runs.span == "2w") & (runs.loss == 0.9)]
    pcol = {"PM2.5": "r", "PM10": "b", "NO2": "g"}
    for pol, mk in zip(POLS, ["o", "s", "^"]):
        g = d[d.pollutant == pol].groupby("rho")
        axs[0].plot(g.ne_safe.mean().index, g.ne_safe.mean().values, marker=mk, ms=3, color=pcol[pol],
                    label=f"SAFE ({POL_TEX[pol]})")
        axs[0].axhline(g.ne_knn_st.mean().iloc[0], ls=":", lw=0.9, color=pcol[pol])
    axs[0].set_xlabel(r"fallback threshold $\rho$")
    axs[0].set_ylabel("normalized error")
    axs[0].set_title("SAFE [ loss prob. = 0.9 ; two weeks ]\n(dotted: KNN-ST)", fontsize=6)
    axs[0].set_ylim(0.22, 0.37)
    axs[0].legend(frameon=True, fontsize=4.5, loc="upper left", ncol=1)
    g = runs.assign(red=100 * (1 - runs.ne_safe / runs.ne_knn_st)).groupby("rho")
    ax2 = axs[1]
    l1 = ax2.plot(g.red.mean().index, g.red.mean().values, "o-", color="r", ms=3, label="mean reduction")
    ax2.set_ylabel("mean NE reduction (%)", color="r", fontsize=6)
    ax2.set_ylim(0, 5.5)
    ax3 = ax2.twinx()
    l2 = ax3.plot(g.fallback_frac.mean().index, 100 * g.fallback_frac.mean().values, "s--",
                  color="b", ms=3, label="fallback applies")
    ax3.set_ylabel("fallback applies (%)", color="b", fontsize=6)
    ax3.set_ylim(0, 105)
    ax3.grid(False)
    ax2.set_xlabel(r"fallback threshold $\rho$")
    ax2.set_title("SAFE [ all 600 Seoul runs ]", fontsize=6)
    ax2.legend(l1 + l2, [l.get_label() for l in l1 + l2], frameon=True, fontsize=4.5, loc=(0.03, 0.33))
    for ax, lab in zip(axs, ["(a)", "(b)"]):
        ax.text(0.5, -0.33, lab, transform=ax.transAxes, ha="center", va="top", fontsize=7)
    fig.tight_layout(w_pad=0.4)
    save(fig, "fig_rho.pdf")


def fig_ga_bars(base, temp):
    """Small bar chart for the graphical abstract: NE at loss 0.4, one year."""
    names = POLS + ["Temperature"]
    data = [base[(base.pollutant == p) & (base.span == "1y") & (base.loss == 0.4)] for p in POLS]
    data.append(temp[temp.loss == 0.4])
    fig, ax = plt.subplots(figsize=(3.0, 1.9))
    x = np.arange(len(names))
    for i, (m, col) in enumerate([("KNN-ST", "ne_knn_st"), ("CS", "ne_cs"), ("SAFE", "ne_safe")]):
        ax.bar(x + (i - 1) * 0.27, [d[col].mean() for d in data], 0.27, color=COL[m], hatch=HATCH[m], edgecolor="k", lw=0.3, label=m)
    ax.set_xticks(x)
    ax.set_xticklabels([POL_TEX.get(n, n) for n in names])
    ax.set_ylabel("normalized error")
    ax.set_title("loss probability 0.4 (Seoul: one year)")
    ax.legend(frameon=False, ncol=3, loc="upper left")
    ax.set_ylim(0, max(d.ne_cs.mean() for d in data) * 1.35)
    save(fig, "ga_bars.pdf")


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def pm(m, s, bold=False):
    txt = f"{m:.4f} $\\pm$ {s:.4f}"
    return f"\\textbf{{{m:.4f}}} $\\pm$ {s:.4f}" if bold else txt


def table_one_year(base, temp):
    lines = []
    blocks = [(POL_TEX[p].replace("$", "\\$") if False else p, base[(base.pollutant == p) & (base.span == "1y")])
              for p in POLS] + [("Temp.", temp)]
    for name, d in blocks:
        first = True
        for p in LOSSES:
            r = d[d.loss == p]
            mk, sk = r.ne_knn_st.mean(), r.ne_knn_st.std()
            ms, ss = r.ne_safe.mean(), r.ne_safe.std()
            mc, sc = r.ne_cs.mean(), r.ne_cs.std()
            best = min(mk, ms, mc)
            red = 100 * (1 - ms / mk)
            label = {"NO2": "NO$_2$"}.get(name, name) if first else ""
            lines.append(f"{label} & {p:.1f} & {pm(mk, sk, mk == best)} & {pm(mc, sc, mc == best)} & "
                         f"{pm(ms, ss, ms == best)} & {red:.1f} & {r.tau.median():.0f} \\\\")
            first = False
        lines.append("\\midrule" if name != "Temp." else "")
    with open(os.path.join(TAB, "tab_one_year.tex"), "w") as f:
        f.write("\n".join(l for l in lines if l) + "\n\\bottomrule\n")


def table_rho(runs):
    lines = []
    for rho, r in runs.groupby("rho"):
        red = 100 * (1 - r.ne_safe / r.ne_knn_st)
        name = f"{rho:.2f}" + (" (no fallback)" if rho == 0 else "")
        lines.append(f"{name} & {r.ne_safe.mean():.4f} & {red.mean():.2f} & {red.min():.2f} & "
                     f"{100 * r.fallback_frac.mean():.1f} & {(r.ne_safe < r.ne_knn_st).sum()} \\\\")
    with open(os.path.join(TAB, "tab_rho.tex"), "w") as f:
        f.write("\n".join(lines) + "\n\\bottomrule\n")


def summary_numbers(runs, base, temp):
    """Print every number quoted in the text."""
    b = base
    red = 100 * (1 - b.ne_safe / b.ne_knn_st)
    print("Seoul runs:", len(b), " SAFE < KNN-ST:", (b.ne_safe < b.ne_knn_st).sum(),
          " SAFE < CS:", (b.ne_safe < b.ne_cs).sum(), " KNN-ST < CS:", (b.ne_knn_st < b.ne_cs).sum())
    print(f"  reduction mean {red.mean():.2f} min {red.min():.2f} max {red.max():.2f}")
    cfg = b.groupby(["pollutant", "span", "loss"])
    diff = cfg[["ne_knn_st", "ne_safe"]].apply(lambda d: (d.ne_knn_st - d.ne_safe).mean())
    sd = cfg[["ne_knn_st", "ne_safe"]].apply(lambda d: max(d.ne_knn_st.std(), d.ne_safe.std()))
    print(f"  max std {max(cfg.ne_safe.std().max(), cfg.ne_knn_st.std().max()):.4f}; configs with std<mean diff:",
          int((sd < diff).sum()), "/", len(diff))
    cfgred = 100 * (1 - cfg.ne_safe.mean() / cfg.ne_knn_st.mean())
    print("  config reduction range", cfgred.min().round(2), cfgred.max().round(2), cfgred.idxmax(), cfgred.idxmin())
    print("  CS NE range", b.groupby(["pollutant", "span", "loss"]).ne_cs.mean().agg(["min", "max"]).round(3).tolist())
    ratio = b.ne_cs / b.ne_safe
    print(f"  CS/SAFE ratio {ratio.min():.2f}-{ratio.max():.2f}  median {ratio.median():.2f}")
    t = b.groupby(["pollutant", "span", "loss"])[["time_knn_st", "time_safe", "time_cs"]].median()
    tr = t.time_safe / t.time_knn_st
    print(f"  time ratio SAFE/KNN-ST {tr.min():.2f}-{tr.max():.2f} median {tr.median():.2f}")
    print("  PM2.5 1y 0.9 times:", t.loc[("PM2.5", "1y", 0.9)].round(2).to_dict())
    print("  tau per pollutant/loss (1y):",
          b[b.span == "1y"].groupby(["pollutant", "loss"]).tau.median().to_dict())
    print("  delta range", b.delta.min().round(3), b.delta.max().round(3))
    print("  fallback (rho .15) mean %", (100 * b.fallback_frac.mean()).round(1))
    print("Temperature:", len(temp), " SAFE<KNN:", (temp.ne_safe < temp.ne_knn_st).sum(),
          " SAFE<CS:", (temp.ne_safe < temp.ne_cs).sum())
    tr2 = 100 * (1 - temp.groupby("loss").ne_safe.mean() / temp.groupby("loss").ne_knn_st.mean())
    print("  temp reduction by loss", tr2.round(2).to_dict(), " tau", temp.tau.median(),
          " delta", temp.delta.median().round(3), " fallback% by loss",
          (100 * temp.groupby("loss").fallback_frac.mean()).round(1).to_dict())
    all_safe = pd.concat([b[["ne_safe", "ne_knn_st", "ne_cs"]], temp[["ne_safe", "ne_knn_st", "ne_cs"]]])
    print("ALL runs:", len(all_safe), " SAFE<KNN:", (all_safe.ne_safe < all_safe.ne_knn_st).sum(),
          " SAFE<=KNN:", (all_safe.ne_safe <= all_safe.ne_knn_st).sum(),
          " SAFE<CS:", (all_safe.ne_safe < all_safe.ne_cs).sum())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--illustrations", action="store_true")
    a = ap.parse_args()
    os.makedirs(TAB, exist_ok=True)
    fig_two_paths()
    fig_confidence()
    if not a.illustrations:
        runs, base, temp = load()
        fig_ne_vs_loss(base, temp)
        fig_reduction_vs_span(base)
        fig_time(base)
        fig_rho(runs)
        fig_ga_bars(base, temp)
        table_one_year(base, temp)
        table_rho(runs)
        summary_numbers(runs, base, temp)
