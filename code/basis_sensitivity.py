"""Basis sensitivity of the jointly fitted classical estimator.

The joint estimator uses a full quadratic basis in the three design
variables (Table 16).  That basis contains the generating form for R0, R1 and C1, which
are affine in the discharge rate, and does not contain it for h.  This script
shows the conclusion does not rest on that choice by repeating the fit with a
linear basis, a quadratic without cross terms and a cubic.

Writes results/basis_sensitivity.csv and results/basis_sensitivity_raw.csv.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

import paths as P  # noqa: E402

import revlib as R  # noqa: E402

RES = P.RESULTS
os.makedirs(RES, exist_ok=True)

ORDERS = ("lin", "quad_nocross", "quad", "cubic")
DENSITIES = (15, 30, 120)
DRAWS = range(1, 6)


def main():
    spec = P.load_spec()
    rows = []
    for n_per in DENSITIES:
        for j in DRAWS:
            df = pd.read_csv(spec[f"n{n_per}_D{j}"]["csv"])
            for order in ORDERS:
                _, agg = R.joint_nls(df, order=order)
                rows.append(dict(n_per=n_per, draw=j, order=order,
                                 n_unknowns=agg["n_unknowns"],
                                 **{f"mape_{k}": agg[f"mape_{k}"]
                                    for k in R.PARAM_NAMES}))
            print(f"[n{n_per}_D{j}] done", flush=True)
    out = pd.DataFrame(rows)
    agg = out.groupby(["n_per", "order", "n_unknowns"])[
        [f"mape_{k}" for k in R.PARAM_NAMES]].mean().round(3).reset_index()
    agg.to_csv(os.path.join(RES, "basis_sensitivity.csv"), index=False)
    out.to_csv(os.path.join(RES, "basis_sensitivity_raw.csv"), index=False)
    print(agg.to_string(index=False))


if __name__ == "__main__":
    main()
