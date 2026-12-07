"""Information floor for estimators that fuse information across conditions.

The per-point Cramer-Rao bound constrains an estimator that sees one operating
condition at a time. It does not constrain the network, which sees all 36 at
once, nor any other estimator that fuses conditions, so a fused floor is
needed before the routes can be compared on one scale (Table 9).

For a parameterisation ln theta_j(x) = sum_k beta_jk phi_k(x) the stacked
sensitivity with respect to beta gives a Fisher matrix over the coefficient
vector. The delta method then returns the implied standard deviation of each
parameter at each design point,

    var(ln theta_j(x)) = phi(x)^T Cov(beta_j) phi(x).

Averaging the converted mean absolute error over the 36 design points gives a
floor directly comparable with every number in the results tables. The floor
depends on the basis, which is stated with the result.

Writes results/fused_floor.csv and results/fused_floor.json.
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

def _t(n):
    """Two-sided 95 percent Student t quantile on n-1 degrees of freedom.

    Five replicates and ten campaigns are small samples, so the normal
    quantile understates the interval and the t quantile is the correct
    one. It is 2.776 at five and 2.262 at ten.
    """
    from scipy import stats
    return float(stats.t.ppf(0.975, n - 1))


RES = P.RESULTS
os.makedirs(RES, exist_ok=True)
MAE = 0.7978845608028654          # E|e| / sigma for a zero-mean Gaussian


def per_point_floor(df):
    out = []
    for (c, re, d_mm), g in df.groupby(["C_rate", "Reynolds", "thickness"]):
        tq = np.sort(g["time"].to_numpy())
        th = np.array([R.true_r0(c), R.true_r1(c), R.true_c1(c),
                       R.true_h(re, d_mm * 1e-3)])
        j = R.log_sensitivity(c, d_mm, th, tq, "TV")
        sd = np.sqrt(np.diag(np.linalg.inv(j.T @ j))) * 100.0
        out.append(dict(C_rate=c, Reynolds=re, thickness=d_mm,
                        **{k: float(sd[i]) for i, k in enumerate(PARAM_NAMES)}))
    return pd.DataFrame(out)


def fused_floor(df, order="quad"):
    """Cramer-Rao floor for the jointly parameterised estimator."""
    groups = []
    for (c, re, d_mm), g in df.groupby(["C_rate", "Reynolds", "thickness"]):
        tq = np.sort(g["time"].to_numpy())
        groups.append((float(c), float(re), float(d_mm), tq))

    phi = np.vstack([R.basis(c, re, d, order) for c, re, d, _ in groups])
    n_b = phi.shape[1]
    n_y = sum(2 * len(tq) for *_, tq in groups)

    # stacked sensitivity with respect to the 4 * n_b coefficients
    big = np.zeros((n_y, 4 * n_b))
    row = 0
    for i, (c, re, d_mm, tq) in enumerate(groups):
        th = np.array([R.true_r0(c), R.true_r1(c), R.true_c1(c),
                       R.true_h(re, d_mm * 1e-3)])
        j_loc = R.log_sensitivity(c, d_mm, th, tq, "TV")   # (2n, 4)
        m = j_loc.shape[0]
        for p in range(4):
            # d y / d beta_pk = (d y / d ln theta_p) * phi_k(x_i)
            big[row:row + m, p * n_b:(p + 1) * n_b] = \
                np.outer(j_loc[:, p], phi[i])
        row += m

    fim = big.T @ big
    cov = np.linalg.pinv(fim)
    rows = []
    for i, (c, re, d_mm, tq) in enumerate(groups):
        rec = dict(C_rate=c, Reynolds=re, thickness=d_mm)
        for p, name in enumerate(PARAM_NAMES):
            block = cov[p * n_b:(p + 1) * n_b, p * n_b:(p + 1) * n_b]
            var = float(phi[i] @ block @ phi[i])
            rec[name] = 100.0 * np.sqrt(max(var, 0.0))
        rows.append(rec)
    out = pd.DataFrame(rows)
    out["order"] = order
    out["n_unknowns"] = 4 * n_b
    return out


N_DRAWS = 10


def main():
    """Floors are averaged over the same campaigns the routes are scored on.

    Both bounds depend on the sampling plan, and the plans differ from draw
    to draw, so a floor computed on one campaign cannot be compared with an
    error averaged over ten. Draw 1 of the 15-sample set, for instance, is a
    noticeably less informative plan than the average.
    """
    spec = P.load_spec()
    summary = {}
    frames = []
    for n_per in (8, 15, 30, 60, 120):
        pp_draws, ff_draws = [], {"lin": [], "quad": []}
        for j in range(1, N_DRAWS + 1):
            df = pd.read_csv(spec[f"n{n_per}_D{j}"]["csv"])
            pp_draws.append(per_point_floor(df))
            for order in ("lin", "quad"):
                ff = fused_floor(df, order)
                ff["n_per"] = n_per
                ff["draw"] = j
                ff_draws[order].append(ff)
                frames.append(ff)

        rec = dict(n_per=n_per, n_draws=N_DRAWS)
        rec["per_point_sd"] = {
            k: float(np.mean([d[k].mean() for d in pp_draws]))
            for k in PARAM_NAMES}
        rec["per_point_mae"] = {k: v * MAE
                                for k, v in rec["per_point_sd"].items()}
        rec["per_point_mae_ci"] = {
            k: float(_t(N_DRAWS) * np.std([d[k].mean() * MAE for d in pp_draws],
                                   ddof=1) / np.sqrt(N_DRAWS))
            for k in PARAM_NAMES}
        rec["fused_mae"] = {}
        for order in ("lin", "quad"):
            rec["fused_mae"][order] = {
                k: float(np.mean([d[k].mean() * MAE
                                  for d in ff_draws[order]]))
                for k in PARAM_NAMES}
            rec[f"gain_{order}"] = {
                k: rec["per_point_mae"][k] / rec["fused_mae"][order][k]
                for k in PARAM_NAMES}
        summary[str(n_per)] = rec
        print(f"n={n_per:4d}  per-point MAE floor "
              f"{[round(rec['per_point_mae'][k], 2) for k in PARAM_NAMES]}"
              f"  +/- {[round(rec['per_point_mae_ci'][k], 2) for k in PARAM_NAMES]}")
        for order in ("lin", "quad"):
            print(f"          fused ({order:4s}) MAE floor "
                  f"{[round(rec['fused_mae'][order][k], 3) for k in PARAM_NAMES]}"
                  f"   gain "
                  f"{[round(rec[f'gain_{order}'][k], 1) for k in PARAM_NAMES]}")

    pd.concat(frames, ignore_index=True).to_csv(
        os.path.join(RES, "fused_floor.csv"), index=False)
    with open(os.path.join(RES, "fused_floor.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print("\nwritten", os.path.join(RES, "fused_floor.json"))


if __name__ == "__main__":
    main()
