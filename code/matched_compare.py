"""Compare the learned route with the classical routes on identical campaigns.

Table 18 sets a five-replicate learned mean against a ten-campaign
classical mean, which is sound but not paired. The learned replicates are
trained on campaigns D1 to D5, and the classical routes were scored on those
same campaigns among the ten, so a paired comparison on the shared five is
available and is tighter.

Also reports how the learned route and the per-point route degrade between 30
and 15 samples per condition.

Writes results/matched_compare.json.
"""

from __future__ import annotations

import glob
import json
import os
import sys
from math import comb

import numpy as np
import pandas as pd

import paths as P  # noqa: E402

RES = P.RESULTS
RUNS = P.REPLICATES
PARAMS = ("R0", "R1", "C1", "h")
DRAWS = (1, 2, 3, 4, 5)


def sign_p(wins, n):
    k = min(wins, n - wins)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def pinn_by_draw(n_per):
    out = {}
    for path in glob.glob(os.path.join(RUNS, f"pinn_n{n_per}_D*N*", "summary.json")):
        tag = os.path.basename(os.path.dirname(path))
        seeds = tag.split("_")[2]
        draw = int(seeds.split("N")[0][1:])
        net = int(seeds.split("N")[1])
        if draw != net:                 # skip the initialisation-only run
            continue
        s = json.load(open(path))
        out[draw] = {k: s[f"mape_{k}_readout"] for k in PARAMS}
        out[draw]["rmse_T"] = s["rmse_T_noisy"]
    return out


def main():
    cs = pd.read_csv(os.path.join(RES, "classical_study.csv"))
    report = {}
    for n_per in (15, 30):
        pin = pinn_by_draw(n_per)
        have = sorted(d for d in DRAWS if d in pin)
        if not have:
            print(f"n={n_per}: no learned replicates yet")
            continue
        rec = {"draws": have, "n": len(have)}
        print(f"\n=== {n_per} samples per condition, "
              f"{len(have)} shared campaigns ===")
        print(f"{'param':5s} {'learned':>9s} {'joint':>9s} {'per-point':>10s}"
              f"   {'joint wins':>10s} {'p':>7s}")
        for k in PARAMS:
            lv = np.array([pin[d][k] for d in have])
            jv = np.array([cs[(cs.route == "joint") & (cs.n_per == n_per)
                              & (cs.draw == d)][f"mape_{k}"].iloc[0]
                           for d in have])
            nv = np.array([cs[(cs.route == "nls") & (cs.n_per == n_per)
                              & (cs.draw == d)][f"mape_{k}"].iloc[0]
                           for d in have])
            wins = int((jv < lv).sum())
            rec[k] = dict(learned_mean=float(lv.mean()),
                          learned_sd=float(lv.std(ddof=1)) if len(lv) > 1 else 0.0,
                          joint_mean=float(jv.mean()),
                          nls_mean=float(nv.mean()),
                          joint_wins=wins, n=len(have),
                          p_sign=sign_p(wins, len(have)),
                          ratio_learned_over_joint=float(lv.mean() / jv.mean()),
                          ratio_nls_over_learned=float(nv.mean() / lv.mean()))
            print(f"{k:5s} {lv.mean():9.2f} {jv.mean():9.2f} {nv.mean():10.2f}"
                  f"   {wins:4d}/{len(have):<5d} {rec[k]['p_sign']:7.4f}")
        report[str(n_per)] = rec

    if "15" in report and "30" in report:
        print("\n=== does the learned route degrade between 30 and 15? ===")
        for k in PARAMS:
            a = report["30"][k]["learned_mean"]
            b = report["15"][k]["learned_mean"]
            print(f"  {k:3s} learned {a:8.2f} at 30 -> {b:8.2f} at 15"
                  f"   ratio {b / a:5.2f}")
            a = report["30"][k]["nls_mean"]
            b = report["15"][k]["nls_mean"]
            print(f"      per-point {a:8.2f} -> {b:8.2f}   ratio {b / a:5.2f}")

    with open(os.path.join(RES, "matched_compare.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    print("\nwritten", os.path.join(RES, "matched_compare.json"))


if __name__ == "__main__":
    main()
