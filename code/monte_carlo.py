"""Monte-Carlo validation of the Cramer-Rao bound and bias-variance split.

Bias-variance analysis of the two classical estimators against the bound
(Table 17).

The sampling plan is held fixed and only the measurement noise is redrawn,
which is the experiment the Cramer-Rao bound actually describes: it bounds
the covariance of an unbiased estimator at a given design.  Replicates that
also redraw the sampling times are reported separately in
classical_study.py, since those change the design and therefore the bound.

Writes results/monte_carlo_<route>_n<n>.csv, the matching summary tables and
results/monte_carlo.json.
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
from revlib import PARAM_NAMES  # noqa: E402

RESULTS = P.RESULTS
os.makedirs(RESULTS, exist_ok=True)

N_REP = 200
SAMPLE_SEED = 1001          # the sampling plan of draw D1, held fixed


def crlb_table(df):
    rows = []
    for (c, re, d_mm), g in df.groupby(["C_rate", "Reynolds", "thickness"]):
        tq = np.sort(g["time"].to_numpy())
        th = np.array([R.true_r0(c), R.true_r1(c), R.true_c1(c),
                       R.true_h(re, d_mm * 1e-3)])
        j = R.log_sensitivity(c, d_mm, th, tq, "TV")
        sd = np.sqrt(np.diag(np.linalg.inv(j.T @ j))) * 100.0
        rows.append(dict(C_rate=c, Reynolds=re, thickness=d_mm,
                         **{f"crlb_{n}": float(sd[k])
                            for k, n in enumerate(PARAM_NAMES)}))
    return pd.DataFrame(rows)


def run_density(n_per, n_rep=N_REP, do_joint=True):
    print(f"\n===== n_per = {n_per}, {n_rep} noise realisations =====",
          flush=True)
    base = R.generate_campaign(n_per=n_per, sample_seed=SAMPLE_SEED,
                               noise_seed=90000)
    crlb = crlb_table(base)

    rec_point, rec_joint = [], []
    t0 = time.time()
    for r in range(n_rep):
        df = R.generate_campaign(n_per=n_per, sample_seed=SAMPLE_SEED,
                                 noise_seed=50000 + r)
        out, _ = R.pointwise_nls(df)
        out["rep"] = r
        rec_point.append(out)
        if do_joint:
            outj, _ = R.joint_nls(df, order="quad")
            outj["rep"] = r
            rec_joint.append(outj)
        if (r + 1) % 25 == 0:
            print(f"  {r + 1}/{n_rep} reps, {time.time() - t0:.0f} s",
                  flush=True)

    res = {}
    for label, rec in (("pointwise", rec_point), ("joint", rec_joint)):
        if not rec:
            continue
        allr = pd.concat(rec, ignore_index=True)
        allr.to_csv(os.path.join(RESULTS,
                                 f"monte_carlo_{label}_n{n_per}.csv"),
                    index=False)
        rows = []
        for (c, re, d_mm), g in allr.groupby(["C_rate", "Reynolds",
                                              "thickness"]):
            row = dict(C_rate=c, Reynolds=re, thickness=d_mm)
            for name in PARAM_NAMES:
                err = g[f"{name}_err"].to_numpy()        # percent
                row[f"bias_{name}"] = float(err.mean())
                row[f"std_{name}"] = float(err.std(ddof=1))
                row[f"rmse_{name}"] = float(np.sqrt(np.mean(err ** 2)))
                row[f"mae_{name}"] = float(np.mean(np.abs(err)))
            rows.append(row)
        emp = pd.DataFrame(rows).merge(crlb, on=["C_rate", "Reynolds",
                                                 "thickness"])
        for name in PARAM_NAMES:
            emp[f"ratio_{name}"] = emp[f"std_{name}"] / emp[f"crlb_{name}"]
            emp[f"var_share_{name}"] = (emp[f"std_{name}"] ** 2
                                        / emp[f"rmse_{name}"] ** 2)
        emp.to_csv(os.path.join(RESULTS,
                                f"monte_carlo_summary_{label}_n{n_per}.csv"),
                   index=False)
        res[label] = dict(
            n_per=n_per, n_rep=n_rep,
            bias_mean={n: float(emp[f"bias_{n}"].mean()) for n in PARAM_NAMES},
            abs_bias_mean={n: float(emp[f"bias_{n}"].abs().mean())
                           for n in PARAM_NAMES},
            std_mean={n: float(emp[f"std_{n}"].mean()) for n in PARAM_NAMES},
            rmse_mean={n: float(emp[f"rmse_{n}"].mean()) for n in PARAM_NAMES},
            mae_mean={n: float(emp[f"mae_{n}"].mean()) for n in PARAM_NAMES},
            crlb_mean={n: float(emp[f"crlb_{n}"].mean()) for n in PARAM_NAMES},
            std_over_crlb={n: float(emp[f"ratio_{n}"].mean())
                           for n in PARAM_NAMES},
            variance_share_of_mse={n: float(emp[f"var_share_{n}"].mean())
                                   for n in PARAM_NAMES})
        print(f"  [{label}] bias {res[label]['abs_bias_mean']}")
        print(f"  [{label}] std/CRLB {res[label]['std_over_crlb']}")
    return res


def main():
    out = {}
    for n_per in (120, 15):
        out[str(n_per)] = run_density(n_per)
    with open(os.path.join(RESULTS, "monte_carlo.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print("\nwritten", os.path.join(RESULTS, "monte_carlo.json"))


if __name__ == "__main__":
    main()
