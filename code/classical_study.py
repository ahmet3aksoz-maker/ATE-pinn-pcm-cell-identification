"""Classical estimators over the replicate campaigns.

Scores the classical routes on ten independent campaigns at each of five
densities (Tables 13 and 15).

Three routes per campaign:
  nls        per-point nonlinear least squares, route 5 of Table 11
  joint      smooth parameter functions fitted jointly across all 36
             conditions, generic full-quadratic basis in the normalised
             operating point
  spline     per-trajectory smoothing spline plus the paper's
             physics-projected read-out, route 4 of Table 11

Output: results/classical_study.csv, one row per (route, density, draw).
"""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd

import paths as P  # noqa: E402

import revlib as R  # noqa: E402
import spline_readout as R5  # noqa: E402

RESULTS = P.RESULTS
os.makedirs(RESULTS, exist_ok=True)

DENSITIES = (8, 15, 30, 60, 120)
DRAWS = range(1, 11)


def spline_agg(df, mode="gcv"):
    rows = []
    for (c_rate, re, d_mm), g in df.groupby(["C_rate", "Reynolds",
                                             "thickness"]):
        est = R5.spline_point(g, c_rate, re, d_mm, mode)
        truth = dict(R0=R.true_r0(c_rate), R1=R.true_r1(c_rate),
                     C1=R.true_c1(c_rate), h=R.true_h(re, d_mm * 1e-3))
        rows.append({f"{k}_err": 100.0 * (est[k] - truth[k]) / truth[k]
                     for k in R.PARAM_NAMES})
    out = pd.DataFrame(rows)
    return {f"mape_{k}": float(out[f"{k}_err"].abs().mean())
            for k in R.PARAM_NAMES}


def main():
    spec = P.load_spec()
    rows = []
    for n_per in DENSITIES:
        for j in DRAWS:
            key = f"n{n_per}_D{j}"
            df = pd.read_csv(spec[key]["csv"])

            t0 = time.time()
            _, agg = R.pointwise_nls(df)
            rows.append(dict(route="nls", n_per=n_per, draw=j,
                             wall_s=time.time() - t0,
                             **{k: v for k, v in agg.items()
                                if k.startswith("mape")}))

            t0 = time.time()
            _, aggj = R.joint_nls(df, order="quad")
            rows.append(dict(route="joint", n_per=n_per, draw=j,
                             wall_s=time.time() - t0,
                             n_unknowns=aggj["n_unknowns"],
                             **{k: v for k, v in aggj.items()
                                if k.startswith("mape")}))

            t0 = time.time()
            aggs = spline_agg(df)
            rows.append(dict(route="spline", n_per=n_per, draw=j,
                             wall_s=time.time() - t0, **aggs))

            print(f"[{key}] nls {agg['mape_R0']:.2f}/{agg['mape_R1']:.2f}/"
                  f"{agg['mape_C1']:.2f}/{agg['mape_h']:.2f} | "
                  f"joint {aggj['mape_R0']:.2f}/{aggj['mape_R1']:.2f}/"
                  f"{aggj['mape_C1']:.2f}/{aggj['mape_h']:.2f} | "
                  f"spline {aggs['mape_R0']:.2f}/{aggs['mape_R1']:.2f}/"
                  f"{aggs['mape_C1']:.2f}/{aggs['mape_h']:.2f}", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RESULTS, "classical_study.csv"), index=False)
    print("\n== mean over draws ==")
    piv = out.groupby(["route", "n_per"])[
        [f"mape_{k}" for k in R.PARAM_NAMES]].mean().round(2)
    print(piv)
    print("\nwritten", os.path.join(RESULTS, "classical_study.csv"))


if __name__ == "__main__":
    main()
