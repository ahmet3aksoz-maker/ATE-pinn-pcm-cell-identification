"""Practical identifiability by discharge rate (Table 8).

For every design point of the campaign the Fisher matrix is formed in
log-parameter coordinates on the campaign's own sampling instants. The
correlations implied by its inverse, the largest correlation involving h and
the condition numbers for the combined record and for temperature alone are
then summarised per discharge rate.

Writes results/corr_by_rate.csv.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import paths as P
import revlib as R


def main():
    df = pd.read_csv(P.data("camp.csv"))
    rows = []
    for (c, re, d_mm), g in df.groupby(["C_rate", "Reynolds", "thickness"]):
        tq = np.sort(g["time"].to_numpy())
        th = np.array([R.true_r0(c), R.true_r1(c), R.true_c1(c),
                       R.true_h(re, d_mm * 1e-3)])
        j_tv = R.log_sensitivity(c, d_mm, th, tq, "TV")
        j_t = R.log_sensitivity(c, d_mm, th, tq, "T")
        info = R.crlb_from_fim(j_tv.T @ j_tv)
        eig_t = np.linalg.eigvalsh(j_t.T @ j_t)
        corr = info["corr"]
        rows.append(dict(C_rate=c, Reynolds=re, thickness=d_mm,
                         rho_R0R1=corr[0, 1], rho_R0C1=corr[0, 2],
                         rho_R1C1=corr[1, 2],
                         max_abs_rho_h=float(np.max(np.abs(corr[3, :3]))),
                         cond_F=info["cond"],
                         cond_F_T=float(eig_t[-1] / eig_t[0])))
    pts = pd.DataFrame(rows)

    agg = dict(rho_R0R1="mean", rho_R0C1="mean", rho_R1C1="mean",
               max_abs_rho_h="max", cond_F="mean", cond_F_T="mean")
    by_rate = pts.groupby("C_rate").agg(agg).reset_index()
    by_rate["C_rate"] = by_rate["C_rate"].map(lambda v: f"{v:g}C")
    overall = pts.agg(agg).to_dict()
    overall["C_rate"] = "All"
    out = pd.concat([by_rate, pd.DataFrame([overall])], ignore_index=True)
    out.to_csv(P.result("corr_by_rate.csv"), index=False)
    print(out.to_string(index=False, float_format=lambda v: f"{v:.4g}"))


if __name__ == "__main__":
    main()
