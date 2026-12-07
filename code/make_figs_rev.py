"""The density figure and the identifiability figure.

fig10_density.png  Figure 11. Accuracy against samples per operating condition
                   for the four identification routes, with 95 percent
                   intervals over independent draws and the information
                   floors.
fig9_ident.png     Figure 6. Identifiability panel, the profile of the
                   objective against the quadratic the bound assumes, the
                   parameter correlation matrix, the flatness of three
                   objectives and the bias-variance split of the two
                   classical estimators.

Style matched to make_figs.py.
"""

from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import paths as P  # noqa: E402

import revlib as R  # noqa: E402

def _t(n):
    """Two-sided 95 percent Student t quantile on n-1 degrees of freedom.

    Five replicates and ten campaigns are small samples, so the normal
    quantile understates the interval and the t quantile is the correct
    one. It is 2.776 at five and 2.262 at ten.
    """
    from scipy import stats
    return float(stats.t.ppf(0.975, n - 1))


RES = P.RESULTS
RUNS = P.REPLICATES
OUT = P.FIGS
os.makedirs(OUT, exist_ok=True)

CB = ['#0173B2', '#DE8F05', '#029E73', '#CC78BC']
plt.rcParams.update({'font.size': 13, 'axes.titlesize': 15,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.alpha': 0.3,
                     'figure.dpi': 200, 'savefig.dpi': 200})
PARAMS = ("R0", "R1", "C1", "h")
PLABEL = {"R0": "$R_0$", "R1": "$R_1$", "C1": "$C_1$", "h": "$h$"}

ROUTE_STYLE = {
    "nls":    dict(color=CB[0], marker="o", label="Per-point NLS"),
    "joint":  dict(color=CB[2], marker="s", label="Joint classical"),
    "spline": dict(color=CB[1], marker="^", label="Spline read-out"),
    "pinn":   dict(color=CB[3], marker="D", label="PINN read-out"),
}


def ci95(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float(x.mean()) if len(x) else np.nan, 0.0
    return float(x.mean()), float(_t(len(x)) * x.std(ddof=1) / np.sqrt(len(x)))


def pinn_table():
    """mean and 95 percent interval of the read-out, per density."""
    rows = []
    for path in sorted(glob.glob(os.path.join(RUNS, "pinn_*", "summary.json"))):
        tag = os.path.basename(os.path.dirname(path))
        _, dens, seeds = tag.split("_")
        draw = int(seeds.split("N")[0][1:])
        net = int(seeds.split("N")[1])
        if net != draw:        # keep only the matched replicates, D<j>N<j>
            continue
        s = json.load(open(path))
        rows.append(dict(n_per=int(dens[1:]),
                         **{f"mape_{k}": s[f"mape_{k}_readout"] for k in PARAMS}))
    return pd.DataFrame(rows)


def floor_table():
    """Per-point and fused floors, averaged over the same ten campaigns
    the routes are scored on. fused_floor.py writes both."""
    p = os.path.join(RES, "fused_floor.json")
    data = json.load(open(p))
    rows = []
    for n_per in (8, 15, 30, 60, 120):
        rec = data[str(n_per)]
        row = dict(n_per=n_per)
        for k in PARAMS:
            row[k] = rec["per_point_mae"][k]
            row["fused_" + k] = rec["fused_mae"]["quad"][k]
        rows.append(row)
    return pd.DataFrame(rows).sort_values("n_per")


def fig_density():
    cs = pd.read_csv(os.path.join(RES, "classical_study.csv"))
    pn = pinn_table()
    fl = floor_table()

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.0))
    tags = "abcd"
    for i, name in enumerate(PARAMS):
        ax = axes[i // 2, i % 2]
        for route in ("nls", "joint", "spline"):
            g = cs[cs.route == route]
            xs, ms, es = [], [], []
            for n_per, gg in g.groupby("n_per"):
                m, h = ci95(gg[f"mape_{name}"])
                xs.append(n_per)
                ms.append(m)
                es.append(h)
            st = ROUTE_STYLE[route]
            ax.errorbar(xs, ms, yerr=es, lw=2.0, ms=6, capsize=3,
                        color=st["color"], marker=st["marker"],
                        label=st["label"])
        if len(pn):
            xs, ms, es = [], [], []
            for n_per, gg in pn.groupby("n_per"):
                m, h = ci95(gg[f"mape_{name}"])
                xs.append(n_per)
                ms.append(m)
                es.append(h)
            st = ROUTE_STYLE["pinn"]
            ax.errorbar(xs, ms, yerr=es, lw=2.0, ms=7, capsize=3,
                        color=st["color"], marker=st["marker"],
                        label=st["label"], linestyle="none")
        ax.plot(fl.n_per, fl[name], 'k--', lw=1.4,
                label="Per-point floor")
        ax.plot(fl.n_per, fl["fused_" + name], color='0.45', ls=':', lw=1.8,
                label="Fused floor")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([8, 15, 30, 60, 120])
        ax.set_xticklabels(["8", "15", "30", "60", "120"])
        ax.set_xlabel("Samples per operating condition")
        ax.set_ylabel("Mean absolute error (%)")
        ax.set_title(f"({tags[i]}) {PLABEL[name]}", loc="left")
        if i == 0:
            ax.legend(frameon=False, fontsize=10.5, loc="upper right")
    fig.tight_layout()
    path = os.path.join(OUT, "fig10_density.png")
    fig.savefig(path)
    plt.close(fig)
    print("written", path)


def fig_ident():
    prof = pd.read_csv(os.path.join(RES, "profile_likelihood.csv"))
    ident = json.load(open(os.path.join(RES, "identifiability.json")))
    flat = ident["flatness"]
    corr = np.array(ident["practical"]["corr_mean"])

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.2))

    # (a) profile against the quadratic the bound assumes
    ax = axes[0, 0]
    sel = prof[(prof.C_rate == 9.0) & (prof.Reynolds == 400.0)
               & (prof.thickness == 8.0)]
    for i, name in enumerate(PARAMS):
        g = sel[sel.param == name].sort_values("rel_dev_pct")
        if not len(g):
            continue
        x = g.rel_dev_pct.to_numpy() / g.crlb_pct.iloc[0]
        y = g.dchi2.to_numpy()
        # Centre on the profile minimum. The offset of that minimum from the
        # truth is the estimation error of this one realisation, which is a
        # separate quantity from the curvature being tested here.
        k = int(np.argmin(y))
        ax.plot(x - x[k], y - y[k], color=CB[i], lw=2.0, marker="o", ms=3,
                label=PLABEL[name])
    xx = np.linspace(-3.2, 3.2, 200)
    ax.plot(xx, xx ** 2, 'k--', lw=1.4, label="Quadratic, $\\chi^2 = s^2$")
    ax.axhline(3.84, color='0.4', lw=1.2, ls=':')
    ax.text(-3.05, 4.25, "95 %", color='0.3', fontsize=10)
    ax.set_ylim(0, 12)
    ax.set_xlim(-3.2, 3.2)
    ax.set_xlabel("Deviation in units of the Cramér-Rao $\\sigma$")
    ax.set_ylabel("$\\Delta\\chi^2$ of the profile")
    ax.set_title("(a) Profile curvature against the bound, 9C", loc="left")
    ax.legend(frameon=False, fontsize=10.5, ncol=2)

    # (b) correlation matrix
    ax = axes[0, 1]
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels([PLABEL[k] for k in PARAMS])
    ax.set_yticklabels([PLABEL[k] for k in PARAMS])
    ax.grid(False)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center",
                    fontsize=11,
                    color="white" if abs(corr[i, j]) > 0.6 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, label="Correlation")
    ax.set_title("(b) Estimator correlations", loc="left")

    # (c) flatness of three objectives
    ax = axes[1, 0]
    comp = {"R0": 32.44, "R1": 0.431, "C1": 0.0155, "h": 0.0143}
    w = 0.26
    xs = np.arange(4)
    ax.bar(xs - w, [flat["rise_mean_pct"][k] for k in PARAMS], w,
           color=CB[0], label="Noise-normalised misfit")
    ax.bar(xs, [flat["gauss_newton_pct"][k] for k in PARAMS], w,
           color=CB[2], label="Gauss-Newton prediction")
    ax.bar(xs + w, [comp[k] for k in PARAMS], w,
           color=CB[3], label="Converged composite objective")
    ax.set_yscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels([PLABEL[k] for k in PARAMS])
    ax.set_ylabel("Rise under a 10 % parameter error (%)")
    ax.set_title("(c) Where the flat direction comes from", loc="left")
    ax.legend(frameon=False, fontsize=10.0)

    # (d) bias-variance split
    ax = axes[1, 1]
    p = os.path.join(RES, "monte_carlo.json")
    if os.path.exists(p):
        mc = json.load(open(p))
        dens = "15" if "15" in mc else sorted(mc)[0]
        xs = np.arange(4)
        w = 0.2
        for off, (label, key, col) in enumerate((
                ("Per-point, |bias|", "pointwise", CB[0]),
                ("Per-point, std", "pointwise", CB[1]),
                ("Joint, |bias|", "joint", CB[2]),
                ("Joint, std", "joint", CB[3]))):
            blk = mc[dens].get(key)
            if blk is None:
                continue
            field = "abs_bias_mean" if "bias" in label else "std_mean"
            ax.bar(xs + (off - 1.5) * w, [blk[field][k] for k in PARAMS], w,
                   color=col, label=label)
        ax.set_yscale("log")
        ax.set_xticks(xs)
        ax.set_xticklabels([PLABEL[k] for k in PARAMS])
        ax.set_ylabel("Error component (%)")
        ax.set_title(f"(d) Bias and scatter, {dens} samples per condition",
                     loc="left")
        ax.legend(frameon=False, fontsize=9.5, ncol=2)
    fig.tight_layout()
    path = os.path.join(OUT, "fig9_ident.png")
    fig.savefig(path)
    plt.close(fig)
    print("written", path)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("all", "ident"):
        fig_ident()
    if what in ("all", "density"):
        fig_density()
