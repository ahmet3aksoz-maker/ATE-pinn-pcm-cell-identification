"""Collect the replicate runs and the classical studies into one report.

Reads the training runs under runs/replicates, the classical study, the
Monte-Carlo study and the basis study, and prints the corresponding tables.
Missing runs are listed rather than silently dropped.
"""

from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd

def _t(n):
    """Two-sided 95 percent Student t quantile on n-1 degrees of freedom.

    Five replicates and ten campaigns are small samples, so the normal
    quantile understates the interval and the t quantile is the correct
    one. It is 2.776 at five and 2.262 at ten.
    """
    from scipy import stats
    return float(stats.t.ppf(0.975, n - 1))


import paths as P  # noqa: E402

RES = P.RESULTS
RUNS = P.REPLICATES
PARAMS = ("R0", "R1", "C1", "h")


def ci95(x):
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return float(x.mean()) if n else float("nan"), float("nan")
    return float(x.mean()), float(_t(n) * x.std(ddof=1) / np.sqrt(n))


def load_runs():
    rows = []
    for path in sorted(glob.glob(os.path.join(RUNS, "*", "summary.json"))):
        tag = os.path.basename(os.path.dirname(path))
        s = json.load(open(path))
        kind, dens, seeds = tag.split("_")[0], tag.split("_")[1], tag.split("_")[2]
        rows.append(dict(tag=tag, kind=kind, n_per=int(dens[1:]),
                         draw=int(seeds.split("N")[0][1:]),
                         net=int(seeds.split("N")[1]),
                         wall_s=s.get("wall_s", float("nan")),
                         rmse_T=s.get("rmse_T_noisy", float("nan")),
                         rmse_V_mV=s.get("rmse_V_noisy_mV", float("nan")),
                         **{f"ro_{k}": s[f"mape_{k}_readout"] for k in PARAMS},
                         **{f"dir_{k}": s[f"mape_{k}_direct"] for k in PARAMS}))
    return pd.DataFrame(rows)


def expected_tags():
    tags = [f"pinn_n30_D{j}N{j}" for j in range(1, 6)]
    tags += [f"pinn_n15_D{j}N{j}" for j in range(1, 6)] + ["pinn_n15_D1N2"]
    tags += [f"data_n15_D{j}N{j}" for j in range(1, 6)] + ["data_n30_D1N1"]
    return tags


def fmt4(vals, nd=2):
    return " / ".join(f"{v:.{nd}f}" for v in vals)


def main():
    print("=" * 74)
    print("TRAINING RUNS")
    print("=" * 74)
    runs = load_runs()
    done = set(runs.tag) if len(runs) else set()
    missing = [t for t in expected_tags() if t not in done]
    print(f"finished {len(done)} of {len(expected_tags())}")
    if missing:
        print("still missing:", ", ".join(missing))
    if len(runs):
        cols = ["tag", "wall_s", "rmse_T", "rmse_V_mV"] + \
               [f"ro_{k}" for k in PARAMS] + [f"dir_{k}" for k in PARAMS]
        print(runs[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

        for kind, label in (("pinn", "physics-informed"),
                            ("data", "data-only control")):
          for n_per in sorted(runs[runs.kind == kind].n_per.unique()):
            g = runs[(runs.kind == kind) & (runs.n_per == n_per)]
            rep = g[g.draw == g.net]          # D<j>N<j>, the matched replicates
            if len(rep) >= 2:
                print(f"\n{label}, n={n_per}, {len(rep)} replicates "
                      f"(sampling, noise and init redrawn together)")
                for k in PARAMS:
                    m, h = ci95(rep[f"ro_{k}"])
                    print(f"  read-out {k:3s} mean {m:7.2f}  95% CI +/- {h:6.2f}"
                          f"   min {rep[f'ro_{k}'].min():7.2f}"
                          f"   max {rep[f'ro_{k}'].max():7.2f}")
                for k in PARAMS:
                    m, h = ci95(rep[f"dir_{k}"])
                    print(f"  direct   {k:3s} mean {m:7.2f}  95% CI +/- {h:6.2f}")
                m, h = ci95(rep["rmse_T"])
                print(f"  state T  rmse mean {m:.3f} K  95% CI +/- {h:.3f}")

        # initialisation-only variance, draw 1 held fixed
        g = runs[(runs.kind == "pinn") & (runs.n_per == 15) & (runs.draw == 1)]
        if len(g) >= 2:
            print("\nnetwork initialisation only, data held at draw 1")
            for k in PARAMS:
                v = g[f"ro_{k}"]
                print(f"  read-out {k:3s} " +
                      ", ".join(f"N{int(n)}={x:.2f}"
                                for n, x in zip(g.net, v)) +
                      f"   spread {v.max() - v.min():.2f}")

    print()
    print("=" * 74)
    print("CLASSICAL ROUTES, ten independent draws per density")
    print("=" * 74)
    p = os.path.join(RES, "classical_study.csv")
    if os.path.exists(p):
        cs = pd.read_csv(p)
        for route in ("nls", "joint", "spline"):
            print(f"\n-- {route} --")
            for n_per, g in cs[cs.route == route].groupby("n_per"):
                cells = []
                for k in PARAMS:
                    m, hh = ci95(g[f"mape_{k}"])
                    cells.append(f"{m:.2f}+/-{hh:.2f}")
                print(f"  n={n_per:4d} ({len(g)} draws)  " + "  ".join(cells)
                      + f"   wall {g.wall_s.mean():.1f} s")
    else:
        print("classical_study.csv not written yet")

    print()
    print("=" * 74)
    print("MONTE CARLO, 200 noise realisations at a fixed sampling plan")
    print("=" * 74)
    p = os.path.join(RES, "monte_carlo.json")
    if os.path.exists(p):
        mc = json.load(open(p))
        for dens, blocks in mc.items():
            for label, b in blocks.items():
                print(f"\n n={dens}, {label}")
                print("   bias      ", {k: round(v, 3)
                                        for k, v in b["bias_mean"].items()})
                print("   |bias|    ", {k: round(v, 3)
                                        for k, v in b["abs_bias_mean"].items()})
                print("   std       ", {k: round(v, 3)
                                        for k, v in b["std_mean"].items()})
                print("   rmse      ", {k: round(v, 3)
                                        for k, v in b["rmse_mean"].items()})
                print("   mae       ", {k: round(v, 3)
                                        for k, v in b["mae_mean"].items()})
                print("   CRLB sd   ", {k: round(v, 3)
                                        for k, v in b["crlb_mean"].items()})
                print("   std/CRLB  ", {k: round(v, 3)
                                        for k, v in b["std_over_crlb"].items()})
                print("   var share ", {k: round(v, 3) for k, v in
                                        b["variance_share_of_mse"].items()})
    else:
        print("monte_carlo.json not written yet")

    print()
    print("=" * 74)
    print("BASIS SENSITIVITY OF THE JOINT ESTIMATOR")
    print("=" * 74)
    p = os.path.join(RES, "basis_sensitivity.csv")
    if os.path.exists(p):
        print(pd.read_csv(p).to_string(index=False,
                                       float_format=lambda v: f"{v:.2f}"))
    else:
        print("basis_sensitivity.csv not written yet")


if __name__ == "__main__":
    main()
