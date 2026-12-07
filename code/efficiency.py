"""Efficiency of each classical route against the bound that applies to it.

Averaging a Cramer-Rao floor over sampling plans is not meaningful at sparse
density. The floor depends on the plan, and at 15 samples per condition its
distribution over plans is heavy-tailed, since an unlucky plan can leave a
parameter almost unexcited and send the bound to very large values. A bounded
estimator cannot follow it there, so the mean error can fall below the mean
floor without the estimator being superefficient.

The comparison is therefore made where it is well posed, at each design point
of each campaign, and summarised by the distribution of the ratio

    |relative error| / (0.798 * sigma_CRLB)

over all design points and draws. A median near one says the route is
information-efficient at the bound that applies to it.

Writes results/efficiency.csv and results/efficiency.json.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

import paths as P  # noqa: E402

import revlib as R  # noqa: E402
from fused_floor import fused_floor, per_point_floor  # noqa: E402
from revlib import PARAM_NAMES  # noqa: E402

RES = P.RESULTS
MAE = 0.7978845608028654
DENSITIES = (8, 15, 30, 60, 120)
DRAWS = range(1, 11)
KEY = ["C_rate", "Reynolds", "thickness"]


def main():
    spec = P.load_spec()
    rows = []
    for n_per in DENSITIES:
        for j in DRAWS:
            df = pd.read_csv(spec[f"n{n_per}_D{j}"]["csv"])
            pp_sd = per_point_floor(df)                     # relative sd, %
            fu_sd = fused_floor(df, "quad")                 # relative sd, %
            est_pp, _ = R.pointwise_nls(df)
            est_jt, _ = R.joint_nls(df, order="quad")

            pp_sd = pp_sd.set_index(KEY)
            fu_sd = fu_sd.set_index(KEY)
            for label, est, floor in (("nls", est_pp, pp_sd),
                                      ("joint", est_jt, fu_sd)):
                e = est.set_index(KEY)
                for idx in e.index:
                    for k in PARAM_NAMES:
                        err = abs(float(e.loc[idx, f"{k}_err"]))
                        flo = float(floor.loc[idx, k]) * MAE
                        rows.append(dict(n_per=n_per, draw=j, route=label,
                                         param=k, abs_err=err, floor=flo,
                                         ratio=err / flo))
            print(f"[n{n_per}_D{j}] done", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, "efficiency.csv"), index=False)

    summary = {}
    print("\nratio of absolute error to the applicable floor, per design point")
    print("route  n_per  param   median   q25    q75   mean")
    for (route, n_per, param), g in out.groupby(["route", "n_per", "param"]):
        rec = dict(median=float(g.ratio.median()),
                   q25=float(g.ratio.quantile(0.25)),
                   q75=float(g.ratio.quantile(0.75)),
                   mean=float(g.ratio.mean()), n=int(len(g)))
        summary[f"{route}_n{n_per}_{param}"] = rec
    for route in ("nls", "joint"):
        for n_per in DENSITIES:
            cells = []
            for k in PARAM_NAMES:
                r = summary[f"{route}_n{n_per}_{k}"]
                cells.append(f"{k} {r['median']:.2f}")
            print(f"  {route:6s} n={n_per:4d}  " + "  ".join(cells))
    # one headline number per route and density, pooled over parameters
    pooled = {}
    for (route, n_per), g in out.groupby(["route", "n_per"]):
        pooled[f"{route}_n{n_per}"] = dict(
            median=float(g.ratio.median()),
            q25=float(g.ratio.quantile(0.25)),
            q75=float(g.ratio.quantile(0.75)))
    print("\npooled over the four parameters")
    for route in ("nls", "joint"):
        for n_per in DENSITIES:
            p = pooled[f"{route}_n{n_per}"]
            print(f"  {route:6s} n={n_per:4d}  median {p['median']:.2f}"
                  f"  IQR {p['q25']:.2f} to {p['q75']:.2f}")
    with open(os.path.join(RES, "efficiency.json"), "w") as fh:
        json.dump(dict(per_param=summary, pooled=pooled), fh, indent=2)
    print("\nwritten", os.path.join(RES, "efficiency.json"))


if __name__ == "__main__":
    main()
