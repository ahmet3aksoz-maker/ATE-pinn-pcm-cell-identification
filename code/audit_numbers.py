"""Recompute the replicate statistics of the article from the raw files.

Loads the replicate run outputs and the classical study and prints the means,
the 95 percent Student intervals and the ratios quoted with Tables 14, 15
and 18.

Usage: python audit_numbers.py
"""

from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

import paths as P  # noqa: E402

RES = P.RESULTS
RUNS = P.REPLICATES
PARAMS = ("R0", "R1", "C1", "h")


def ci(v):
    v = np.asarray(v, float)
    n = len(v)
    t = stats.t.ppf(0.975, n - 1)
    return v.mean(), t * v.std(ddof=1) / np.sqrt(n)


def replicates(kind, n_per, key="mape_%s_readout"):
    out = {}
    for d in sorted(glob.glob(os.path.join(RUNS, f"{kind}_n{n_per}_D*N*"))):
        tag = os.path.basename(d).split("_")[2]
        if tag.split("N")[0][1:] != tag.split("N")[1]:
            continue
        s = json.load(open(os.path.join(d, "summary.json")))
        for k in PARAMS:
            out.setdefault(k, []).append(s[key % k])
        out.setdefault("T_clean", []).append(s["rmse_T_clean"])
        out.setdefault("T_noisy", []).append(s["rmse_T_noisy"])
    return out


def main():
    cs = pd.read_csv(os.path.join(RES, "classical_study.csv"))

    print("=" * 70)
    print("LEARNED REPLICATES, mean and 95 percent Student interval")
    print("=" * 70)
    learned = {}
    for n_per in (30, 15):
        rep = replicates("pinn", n_per)
        learned[n_per] = {k: ci(v)[0] for k, v in rep.items()}
        cells = [f"{k} {ci(rep[k])[0]:.2f} +/- {ci(rep[k])[1]:.2f}"
                 for k in PARAMS]
        print(f" n={n_per:3d}  " + "   ".join(cells))
        print(f"        T clean {ci(rep['T_clean'])[0]:.3f} "
              f"+/- {ci(rep['T_clean'])[1]:.3f}   "
              f"T noisy {ci(rep['T_noisy'])[0]:.3f} "
              f"+/- {ci(rep['T_noisy'])[1]:.3f}")
    rep = replicates("data", 15)
    print(" data-only n=15  " + "   ".join(
        f"{k} {ci(rep[k])[0]:.1f} +/- {ci(rep[k])[1]:.1f}" for k in PARAMS))
    print(f"        T noisy {ci(rep['T_noisy'])[0]:.2f}")

    print()
    print("=" * 70)
    print("CLASSICAL, ten campaigns")
    print("=" * 70)
    classical = {}
    for route in ("nls", "joint"):
        for n_per in (30, 15):
            g = cs[(cs.route == route) & (cs.n_per == n_per)]
            classical[(route, n_per)] = {
                k: g[f"mape_{k}"].mean() for k in PARAMS}
            cells = [f"{k} {ci(g[f'mape_{k}'])[0]:.2f} +/- "
                     f"{ci(g[f'mape_{k}'])[1]:.2f}" for k in PARAMS]
            print(f" {route:6s} n={n_per:3d}  " + "   ".join(cells))

    print()
    print("=" * 70)
    print("RATIOS THE TEXT QUOTES")
    print("=" * 70)
    for n_per in (30, 15):
        print(f"\n n={n_per}")
        print("   learned beaten by joint   " + "  ".join(
            f"{k} {learned[n_per][k] / classical[('joint', n_per)][k]:5.2f}"
            for k in PARAMS))
        print("   per-point over learned    " + "  ".join(
            f"{k} {classical[('nls', n_per)][k] / learned[n_per][k]:5.2f}"
            for k in PARAMS))
    print("\n degradation 30 -> 15")
    print("   learned     " + "  ".join(
        f"{k} {learned[15][k] / learned[30][k]:5.2f}" for k in PARAMS))
    print("   per-point   " + "  ".join(
        f"{k} {classical[('nls', 15)][k] / classical[('nls', 30)][k]:5.2f}"
        for k in PARAMS))

    print("\n learned above the fused floor")
    with open(os.path.join(RES, "fused_floor.json")) as fh:
        floors = json.load(fh)
    fu = {n: floors[str(n)]["fused_mae"]["quad"] for n in (30, 15)}
    for n_per in (30, 15):
        print(f"   n={n_per:3d}  " + "  ".join(
            f"{k} {learned[n_per][k] / fu[n_per][k]:5.2f}" for k in PARAMS))


if __name__ == "__main__":
    main()
