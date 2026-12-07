"""Two-factor design over sampling plan and noise realisation.

Varying one factor at a time gives a standard deviation per factor but no way
to check that the factors combine as independent sources, and with ten draws
the estimate is unstable. A crossed design settles both. Five sampling plans
are crossed with five noise draws, giving 25 campaigns, and the campaign-level
mean absolute error is decomposed into a sampling main effect, a noise main
effect and a residual, by the usual sums of squares.

The learned route cannot be run on 25 campaigns within the compute available,
so this is reported for the classical routes and the learned route carries the
replicate spread of Section 4.8 instead (Table 18). This script gives Table 19.

Writes results/factorial_n<n>.json and results/factorial_raw_n<n>.csv.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

import paths as P  # noqa: E402

import revlib as R  # noqa: E402
from revlib import PARAM_NAMES  # noqa: E402

RES = P.RESULTS
N_LEVEL = 5
SAMPLE_SEEDS = [7100 + i for i in range(N_LEVEL)]
NOISE_SEEDS = [8100 + j for j in range(N_LEVEL)]


def run(n_per=15):
    rows = []
    for i, s in enumerate(SAMPLE_SEEDS):
        for j, nz in enumerate(NOISE_SEEDS):
            df = R.generate_campaign(n_per=n_per, sample_seed=s, noise_seed=nz)
            _, agg_n = R.pointwise_nls(df)
            _, agg_j = R.joint_nls(df, order="quad")
            for route, agg in (("nls", agg_n), ("joint", agg_j)):
                rows.append(dict(route=route, samp=i, noise=j,
                                 **{k: agg[f"mape_{k}"] for k in PARAM_NAMES}))
        print(f"  sampling level {i + 1} of {N_LEVEL} done", flush=True)
    return pd.DataFrame(rows)


def decompose(tab, route, param):
    """Sums of squares for a balanced two-way layout with one observation."""
    m = tab[tab.route == route].pivot(index="samp", columns="noise",
                                      values=param).to_numpy()
    a, b = m.shape
    grand = m.mean()
    row = m.mean(axis=1)
    col = m.mean(axis=0)
    ss_samp = b * np.sum((row - grand) ** 2)
    ss_noise = a * np.sum((col - grand) ** 2)
    ss_tot = np.sum((m - grand) ** 2)
    ss_res = ss_tot - ss_samp - ss_noise
    # variance components, expected-mean-square estimators
    ms_res = ss_res / ((a - 1) * (b - 1))
    var_samp = max((ss_samp / (a - 1) - ms_res) / b, 0.0)
    var_noise = max((ss_noise / (b - 1) - ms_res) / a, 0.0)
    total = var_samp + var_noise + ms_res
    return dict(
        mean=float(grand),
        sd_total=float(np.sqrt(total)),
        sd_sampling=float(np.sqrt(var_samp)),
        sd_noise=float(np.sqrt(var_noise)),
        sd_residual=float(np.sqrt(ms_res)),
        share_sampling=float(var_samp / total) if total > 0 else 0.0,
        share_noise=float(var_noise / total) if total > 0 else 0.0,
        share_residual=float(ms_res / total) if total > 0 else 0.0)


def main():
    n_per = int(sys.argv[1]) if len(sys.argv) > 1 else 15
    print(f"crossed design, {N_LEVEL} sampling plans by {N_LEVEL} noise "
          f"draws, {n_per} samples per condition")
    tab = run(n_per)
    tab.to_csv(os.path.join(RES, f"factorial_raw_n{n_per}.csv"), index=False)

    out = {"n_per": n_per, "levels": N_LEVEL}
    print(f"\n{'route':7s} {'par':4s} {'mean':>7s} {'sd tot':>7s} "
          f"{'sd samp':>8s} {'sd noise':>9s} {'sd resid':>9s}")
    for route in ("nls", "joint"):
        out[route] = {}
        for k in PARAM_NAMES:
            d = decompose(tab, route, k)
            out[route][k] = d
            print(f"{route:7s} {k:4s} {d['mean']:7.2f} {d['sd_total']:7.2f} "
                  f"{d['sd_sampling']:8.2f} {d['sd_noise']:9.2f} "
                  f"{d['sd_residual']:9.2f}")
    with open(os.path.join(RES, f"factorial_n{n_per}.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print("\nwritten", os.path.join(RES, f"factorial_n{n_per}.json"))


if __name__ == "__main__":
    main()
