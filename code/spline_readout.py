"""
Smoothing-spline read-out, route 4 of Table 11.

Replaces the physics-informed network with a model-free smoother of the same
noisy records and runs the identical physics-projected read-out of
battwin_ext.readout_point.  Everything downstream of the state fields is
byte-identical to the learned route, so the comparison isolates what the
physics-informed loss contributes over ordinary smoothing.

Stage 0  R0 from the t -> 0+ intercept of the smoothed terminal voltage.
Stage 1  V1 reconstructed from the observation equation, then OLS on the
         polarisation equation for (R1, C1).
Stage 2  bounded one-dimensional match of the energy balance for h.
"""
import json, sys, time
import numpy as np
import pandas as pd
from scipy.interpolate import UnivariateSpline, make_smoothing_spline
from scipy.optimize import minimize_scalar

import battwin_ext as B
import paths as P
CFG = B.CFG


def smooth_fields(tq, y, sigma, mode):
    """Return a callable smoother fitted to (tq, y)."""
    if mode == "gcv":
        return make_smoothing_spline(tq, y)
    if mode == "sigma":
        # classical Reinsch choice s = n * sigma^2
        return UnivariateSpline(tq, y, s=len(tq) * sigma ** 2, k=3)
    raise ValueError(mode)


def spline_point(g, c_rate, re, d_mm, mode, n_grid=400):
    tq = g["time"].to_numpy()
    order = np.argsort(tq)
    tq = tq[order]
    t_meas = g["Tavg"].to_numpy()[order]
    v_meas = g["V_term"].to_numpy()[order]
    # duplicate abscissae break the spline solvers
    keep = np.concatenate([[True], np.diff(tq) > 1e-9])
    tq, t_meas, v_meas = tq[keep], t_meas[keep], v_meas[keep]

    sT = smooth_fields(tq, t_meas, B.SIGMA_T, mode)
    sV = smooth_fields(tq, v_meas, B.SIGMA_V, mode)

    t_end = 3600.0 / c_rate
    grid = np.linspace(0.02 * t_end, 0.95 * t_end, n_grid)
    t_hat = sT(grid)
    v_hat = sV(grid)

    current = c_rate * CFG.cap_ah
    # stage 0: ohmic resistance from the instantaneous voltage relation
    r0_hat = float((CFG.ocv_1 - float(sV(0.0))) / current)
    r0_hat = float(np.clip(r0_hat, CFG.r0_min, CFG.r0_max))

    # stage 1: reconstruct the polarisation voltage, then OLS
    soc = 1.0 - c_rate * grid / 3600.0
    v1_hat = B.ocv_linear(soc) - current * r0_hat - v_hat
    dv1 = np.gradient(v1_hat, grid)
    a_mat = np.column_stack([np.full_like(grid, current), -v1_hat])
    beta, *_ = np.linalg.lstsq(a_mat, dv1, rcond=None)
    c1_hat = float(np.clip(1.0 / beta[0], CFG.c1_min, CFG.c1_max))
    r1_hat = float(np.clip(beta[0] / beta[1], CFG.r1_min, CFG.r1_max))

    # stage 2: bounded one-dimensional match of the energy balance
    def cost(h):
        t_sim, _ = B.sim_lumped(c_rate, r0_hat, r1_hat, c1_hat, h,
                                d_mm * 1e-3, grid)
        return float(np.mean((t_sim - t_hat) ** 2))

    res = minimize_scalar(cost, bounds=(CFG.h_min, CFG.h_max),
                          method="bounded", options=dict(xatol=1e-3))
    return dict(R0=r0_hat, R1=r1_hat, C1=c1_hat, h=float(res.x))


def run(csv_path, out_json, mode):
    df = pd.read_csv(csv_path)
    rows = []
    t0 = time.time()
    for (c_rate, re, d_mm), g in df.groupby(["C_rate", "Reynolds",
                                             "thickness"]):
        est = spline_point(g, c_rate, re, d_mm, mode)
        truth = dict(R0=B.true_r0(c_rate), R1=B.true_r1(c_rate),
                     C1=B.true_c1(c_rate), h=B.true_h(re, d_mm * 1e-3))
        row = dict(C_rate=c_rate, Reynolds=re, thickness=d_mm)
        for k in ("R0", "R1", "C1", "h"):
            row[k] = est[k]
            row[k + "_err"] = 100.0 * (est[k] - truth[k]) / truth[k]
        rows.append(row)
    wall = time.time() - t0
    out = pd.DataFrame(rows)
    agg = {f"mape_{k}": float(out[f"{k}_err"].abs().mean())
           for k in ("R0", "R1", "C1", "h")}
    agg.update({f"worst_{k}": float(out[f"{k}_err"].abs().max())
                for k in ("R0", "R1", "C1", "h")})
    agg["wall_s"] = wall
    agg["smoother"] = mode
    by_rate = {}
    for r, gg in out.groupby("C_rate"):
        by_rate[str(r)] = {k: float(gg[f"{k}_err"].abs().mean())
                           for k in ("R0", "R1", "C1", "h")}
    with open(out_json, "w") as fh:
        json.dump(dict(points=out.to_dict("records"), aggregate=agg,
                       by_rate=by_rate), fh, indent=2)
    print(f"[spline {mode}] wall {wall:.1f} s")
    print(json.dumps(agg, indent=2))
    print("by rate", json.dumps(by_rate, indent=1))
    return agg


if __name__ == "__main__":
    csv = sys.argv[1] if len(sys.argv) > 1 else P.data("camp.csv")
    for mode in ("gcv", "sigma"):
        run(csv, P.result(f"spline_readout_{mode}.json"), mode)
