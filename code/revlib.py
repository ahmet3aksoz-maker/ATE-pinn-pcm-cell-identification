"""Shared helpers of the classical and identifiability analyses.

Three building blocks on top of battwin_ext:

  1. sim_lumped_exact  -- closed-form solution of the 1-RC lumped
     identification model, vectorised over the time grid.  The RK4 path in
     battwin_ext.sim_lumped needs ~30 ms per call, which makes a jointly
     fitted estimator (40 unknowns, 36 conditions) and Monte-Carlo studies
     computationally out of reach.  The closed form is exact, so it is also
     a check on the RK4 grid.  verify_exact() asserts agreement.

  2. generate_campaign -- the campaign generator of battwin_ext with the
     sampling-time draw and the measurement-noise draw placed on separate
     random streams, so the two sources of variability can be separated
     factor by factor.

  3. joint_nls -- a classical estimator that fits smooth parameter
     functions of the operating point jointly across all 36 conditions.

battwin_ext is imported for the physical constants, the truth functions and
the reference RK4 model.
"""

from __future__ import annotations


import numpy as np
import pandas as pd

import battwin_ext as B  # noqa: E402
from battwin_ext import (CFG, DESIGN_C_RATES, DESIGN_REYNOLDS,  # noqa: E402
                         DESIGN_THICKNESS, SIGMA_T, SIGMA_V, ocv_linear,
                         outer_area, thermal_capacitance, true_c1, true_h,
                         true_r0, true_r1)

PARAM_NAMES = ("R0", "R1", "C1", "h")
BOUNDS_LO = np.array([CFG.r0_min, CFG.r1_min, CFG.c1_min, CFG.h_min])
BOUNDS_HI = np.array([CFG.r0_max, CFG.r1_max, CFG.c1_max, CFG.h_max])


# --------------------------------------------------------------------------
# 1. closed-form forward model
# --------------------------------------------------------------------------

def _expdiff(a, k, t):
    """(exp(-k t) - exp(-a t)) / (a - k), stable as a -> k."""
    a = np.asarray(a, float)
    k = np.asarray(k, float)
    t = np.asarray(t, float)
    gap = a - k
    small = np.abs(gap) * np.maximum(t, 1e-300) < 1e-8
    safe_gap = np.where(small, 1.0, gap)
    regular = (np.exp(-k * t) - np.exp(-a * t)) / safe_gap
    # limit: t exp(-a t) * expm1(gap t) / (gap t) -> t exp(-a t)
    limit = t * np.exp(-a * t)
    return np.where(small, limit, regular)


def sim_lumped_exact(c_rate, r0, r1, c1, h, d, t_grid):
    """Exact (T, V1) of the lumped identification model on t_grid.

    C_th dT/dt = I^2 R0 + V1^2 / R1 - h A_out (T - T_inf),  T(0) = T_inf
    dV1/dt     = I / C1 - V1 / (R1 C1),                     V1(0) = 0

    V1 is a single exponential, so the thermal forcing is a sum of three
    exponentials and the energy balance integrates in closed form.
    """
    t = np.asarray(t_grid, float)
    current = c_rate * CFG.cap_ah
    c_th = thermal_capacitance(d)
    area = outer_area(d)

    tau = r1 * c1
    v1 = current * r1 * (-np.expm1(-t / tau))

    a_th = h * area / c_th
    a0 = current ** 2 * (r0 + r1) / c_th
    a1 = -2.0 * current ** 2 * r1 / c_th
    a2 = current ** 2 * r1 / c_th
    k1 = 1.0 / tau
    k2 = 2.0 / tau

    theta = (a0 * (-np.expm1(-a_th * t)) / a_th
             + a1 * _expdiff(a_th, k1, t)
             + a2 * _expdiff(a_th, k2, t))
    return CFG.t_inf + theta, v1


def verify_exact(tol_t=1e-5, tol_v=1e-5, verbose=True):
    """Check the closed form against the RK4 path of battwin_ext on the design grid.

    Tolerances are set by the RK4 reference, not by the closed form.

    battwin_ext.sim_lumped takes 2000 RK4 steps and then interpolates, so its
    own truncation error is of order 1e-6; the closed form has none.  The
    tolerances below are five orders of magnitude under the measurement noise
    (SIGMA_T = 0.3 K, SIGMA_V = 5 mV), so the two paths are interchangeable
    for every estimator in this work.
    """
    worst_t = worst_v = 0.0
    for c in DESIGN_C_RATES:
        for re in DESIGN_REYNOLDS:
            for d in DESIGN_THICKNESS:
                tq = np.linspace(0.0, 3600.0 / c, 400)
                th = (true_r0(c), true_r1(c), true_c1(c), true_h(re, d))
                t_rk, v_rk = B.sim_lumped(c, *th, d, tq)
                t_ex, v_ex = sim_lumped_exact(c, *th, d, tq)
                worst_t = max(worst_t, float(np.max(np.abs(t_rk - t_ex))))
                worst_v = max(worst_v, float(np.max(np.abs(v_rk - v_ex))))
    if verbose:
        print(f"[verify_exact] worst |dT| = {worst_t:.3e} K, "
              f"worst |dV1| = {worst_v:.3e} V")
    assert worst_t < tol_t, worst_t
    assert worst_v < tol_v, worst_v
    return worst_t, worst_v


def measurement(c_rate, d_mm, theta, t_grid):
    """Noise-free (T, V_term) prediction of the identification model."""
    r0, r1, c1, h = theta
    t_sim, v1 = sim_lumped_exact(c_rate, r0, r1, c1, h, d_mm * 1e-3, t_grid)
    soc = 1.0 - c_rate * np.asarray(t_grid, float) / 3600.0
    v_term = ocv_linear(soc) - c_rate * CFG.cap_ah * r0 - v1
    return t_sim, v_term


# --------------------------------------------------------------------------
# 2. campaign generator with separable random streams
# --------------------------------------------------------------------------

DESIGN_POINTS = [(c, re, d) for c in DESIGN_C_RATES
                 for re in DESIGN_REYNOLDS for d in DESIGN_THICKNESS]


def generate_campaign(n_per=15, sample_seed=42, noise_seed=42, path=None,
                      bias_t=0.0, variant="paper"):
    """Campaign with independent sampling-time and measurement-noise draws.

    battwin_ext.generate_dataset drives both draws from one seed, so the two
    sources of run-to-run variability cannot be separated.  The sampling law
    (u**1.4 on [0, t_end], sorted) and the noise law (Gaussian, SIGMA_T,
    SIGMA_V) are unchanged.
    """
    rng_s = np.random.default_rng(sample_seed)
    rng_n = np.random.default_rng(noise_seed)
    frames = []
    for c_rate, re, d in DESIGN_POINTS:
        grid, t_traj, v1_traj, par = B.integrate_case(c_rate, re, d, variant)
        t_end = grid[-1]
        t_samp = np.sort(rng_s.random(n_per) ** 1.4 * t_end)
        temp = np.interp(t_samp, grid, t_traj)
        v1 = np.interp(t_samp, grid, v1_traj)
        soc = 1.0 - c_rate * t_samp / 3600.0
        current = c_rate * CFG.cap_ah
        ocv_fun = B.ocv_cubic if variant == "ocv_nl" else ocv_linear
        v_term = ocv_fun(soc) - current * par["r0"] - v1
        frames.append(pd.DataFrame({
            "time": t_samp,
            "C_rate": np.full(n_per, c_rate),
            "Reynolds": np.full(n_per, re),
            "thickness": np.full(n_per, d * 1e3),
            "Tavg": temp + rng_n.normal(0.0, SIGMA_T, n_per) + bias_t,
            "Tavg_clean": temp,
            "V_term": v_term + rng_n.normal(0.0, SIGMA_V, n_per),
            "V_term_clean": v_term,
            "V1_true": v1,
            "SOC": soc,
            "R0_true": np.full(n_per, par["r0"]),
            "R1_true": np.full(n_per, par["r1"]),
            "C1_true": np.full(n_per, par["c1"]),
            "h_true": np.full(n_per, par["h"]),
            "C_th": np.full(n_per, par["c_th"]),
            "A_out": np.full(n_per, par["area"]),
        }))
    df = pd.concat(frames, ignore_index=True)
    df = df.sample(frac=1.0, random_state=sample_seed).reset_index(drop=True)
    if path:
        df.to_csv(path, index=False)
    return df


def truth_table():
    rows = []
    for c, re, d in DESIGN_POINTS:
        rows.append(dict(C_rate=c, Reynolds=re, thickness=d * 1e3,
                         R0=true_r0(c), R1=true_r1(c), C1=true_c1(c),
                         h=true_h(re, d)))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# 3. design-space basis and the jointly fitted classical estimator
# --------------------------------------------------------------------------

def normalise_design(c_rate, re, d_mm):
    return (np.asarray(c_rate, float) - 6.0) / 3.0, \
           (np.asarray(re, float) - 250.0) / 150.0, \
           (np.asarray(d_mm, float) - 6.0) / 2.0


def basis(c_rate, re, d_mm, order="quad"):
    """Generic smooth basis in the normalised operating point.

    Deliberately generic: a full quadratic in the three design variables,
    the same class for all four parameters.  It is not the functional form
    used by the generator (which is affine in the C-rate for R0, R1 and C1
    and a series resistance law in Re and thickness for h), so the estimator
    is not handed the answer.
    """
    x, y, z = normalise_design(c_rate, re, d_mm)
    one = np.ones_like(x)
    if order == "lin":
        cols = [one, x, y, z]
    elif order == "quad_nocross":
        cols = [one, x, y, z, x * x, y * y, z * z]
    elif order == "quad":
        cols = [one, x, y, z, x * x, y * y, z * z, x * y, x * z, y * z]
    elif order == "cubic":
        cols = [one, x, y, z, x * x, y * y, z * z, x * y, x * z, y * z,
                x ** 3, y ** 3, z ** 3, x * y * z]
    else:
        raise ValueError(order)
    return np.column_stack(cols)


def _theta_from_coeffs(coeffs, phi):
    """coeffs: (4, n_basis) in log space -> theta: (n_points, 4), bounded."""
    log_theta = phi @ coeffs.T
    theta = np.exp(log_theta)
    return np.clip(theta, BOUNDS_LO, BOUNDS_HI)


def joint_nls(df, order="quad", x0_mode="global", verbose=False):
    """Classical estimator with smooth parameter functions, fitted jointly.

    The PINN shares information across the 36
    operating conditions, the per-point least-squares baseline does not.
    This estimator shares the same way a classical method can, by making
    each parameter a smooth function of the operating point and fitting all
    conditions in one weighted least-squares problem.
    """
    from scipy.optimize import least_squares

    groups = []
    for (c_rate, re, d_mm), g in df.groupby(["C_rate", "Reynolds",
                                             "thickness"]):
        order_t = np.argsort(g["time"].to_numpy())
        groups.append(dict(
            c_rate=float(c_rate), re=float(re), d_mm=float(d_mm),
            t=g["time"].to_numpy()[order_t],
            t_meas=g["Tavg"].to_numpy()[order_t],
            v_meas=g["V_term"].to_numpy()[order_t]))

    phi = np.vstack([basis(g["c_rate"], g["re"], g["d_mm"], order)
                     for g in groups])
    n_basis = phi.shape[1]

    if x0_mode == "global":
        start = np.array([0.03, 0.02, 2000.0, 20.0])
    else:
        start = np.asarray(x0_mode, float)
    c0 = np.zeros((4, n_basis))
    c0[:, 0] = np.log(start)

    def residuals(flat):
        coeffs = flat.reshape(4, n_basis)
        theta = _theta_from_coeffs(coeffs, phi)
        out = []
        for i, g in enumerate(groups):
            t_sim, v_sim = measurement(g["c_rate"], g["d_mm"], theta[i],
                                       g["t"])
            out.append((t_sim - g["t_meas"]) / SIGMA_T)
            out.append((v_sim - g["v_meas"]) / SIGMA_V)
        return np.concatenate(out)

    sol = least_squares(residuals, c0.ravel(), method="trf",
                        x_scale="jac", verbose=2 if verbose else 0)
    coeffs = sol.x.reshape(4, n_basis)
    theta = _theta_from_coeffs(coeffs, phi)

    rows = []
    for i, g in enumerate(groups):
        truth = np.array([true_r0(g["c_rate"]), true_r1(g["c_rate"]),
                          true_c1(g["c_rate"]),
                          true_h(g["re"], g["d_mm"] * 1e-3)])
        row = dict(C_rate=g["c_rate"], Reynolds=g["re"], thickness=g["d_mm"])
        for k, name in enumerate(PARAM_NAMES):
            row[name] = float(theta[i, k])
            row[f"{name}_true"] = float(truth[k])
            row[f"{name}_err"] = float(100 * (theta[i, k] - truth[k])
                                       / truth[k])
        rows.append(row)
    out = pd.DataFrame(rows)
    agg = {f"mape_{k}": float(out[f"{k}_err"].abs().mean())
           for k in PARAM_NAMES}
    agg.update({f"worst_{k}": float(out[f"{k}_err"].abs().max())
                for k in PARAM_NAMES})
    agg["n_unknowns"] = int(4 * n_basis)
    agg["order"] = order
    agg["cost"] = float(sol.cost)
    agg["nfev"] = int(sol.nfev)
    return out, agg


def pointwise_nls(df, exact=True):
    """Per-point nonlinear least squares, route 5 of Table 11.

    Identical objective and bounds to battwin_ext.nls_baseline; the forward
    model is the closed form rather than RK4 (verified equivalent), which is
    what makes the Monte-Carlo studies affordable.
    """
    from scipy.optimize import least_squares

    rows = []
    for (c_rate, re, d_mm), g in df.groupby(["C_rate", "Reynolds",
                                             "thickness"]):
        order_t = np.argsort(g["time"].to_numpy())
        tq = g["time"].to_numpy()[order_t]
        t_meas = g["Tavg"].to_numpy()[order_t]
        v_meas = g["V_term"].to_numpy()[order_t]

        def resid(theta):
            t_sim, v_sim = measurement(c_rate, d_mm, theta, tq) if exact \
                else _resid_rk4(c_rate, d_mm, theta, tq)
            return np.concatenate([(t_sim - t_meas) / SIGMA_T,
                                   (v_sim - v_meas) / SIGMA_V])

        sol = least_squares(resid, np.array([0.03, 0.02, 2000.0, 20.0]),
                            bounds=(BOUNDS_LO, BOUNDS_HI), method="trf")
        truth = np.array([true_r0(c_rate), true_r1(c_rate), true_c1(c_rate),
                          true_h(re, d_mm * 1e-3)])
        row = dict(C_rate=c_rate, Reynolds=re, thickness=d_mm)
        for k, name in enumerate(PARAM_NAMES):
            row[name] = float(sol.x[k])
            row[f"{name}_true"] = float(truth[k])
            row[f"{name}_err"] = float(100 * (sol.x[k] - truth[k]) / truth[k])
        rows.append(row)
    out = pd.DataFrame(rows)
    agg = {f"mape_{k}": float(out[f"{k}_err"].abs().mean())
           for k in PARAM_NAMES}
    agg.update({f"worst_{k}": float(out[f"{k}_err"].abs().max())
                for k in PARAM_NAMES})
    return out, agg


def _resid_rk4(c_rate, d_mm, theta, tq):
    r0, r1, c1, h = theta
    t_sim, v1 = B.sim_lumped(c_rate, r0, r1, c1, h, d_mm * 1e-3, tq)
    soc = 1.0 - c_rate * tq / 3600.0
    return t_sim, ocv_linear(soc) - c_rate * CFG.cap_ah * r0 - v1


# --------------------------------------------------------------------------
# sensitivity, Fisher information, CRLB
# --------------------------------------------------------------------------

def log_sensitivity(c_rate, d_mm, theta, t_grid, channels="TV"):
    """J[i, k] = d y_i / d ln(theta_k), y scaled by its noise standard deviation."""
    theta = np.asarray(theta, float)
    blocks = []
    for k in range(4):
        step = 1e-4
        tp, tm = theta.copy(), theta.copy()
        tp[k] *= np.exp(step)
        tm[k] *= np.exp(-step)
        t_p, v_p = measurement(c_rate, d_mm, tp, t_grid)
        t_m, v_m = measurement(c_rate, d_mm, tm, t_grid)
        col = []
        if "T" in channels:
            col.append((t_p - t_m) / (2 * step) / SIGMA_T)
        if "V" in channels:
            col.append((v_p - v_m) / (2 * step) / SIGMA_V)
        blocks.append(np.concatenate(col))
    return np.column_stack(blocks)


def fisher_point(c_rate, re, d_mm, t_grid, channels="TV"):
    theta = np.array([true_r0(c_rate), true_r1(c_rate), true_c1(c_rate),
                      true_h(re, d_mm * 1e-3)])
    j = log_sensitivity(c_rate, d_mm, theta, t_grid, channels)
    fim = j.T @ j
    return j, fim


def crlb_from_fim(fim):
    """Relative standard deviations in percent, correlation matrix, conditioning."""
    cov = np.linalg.inv(fim)
    sd = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sd, sd)
    eig = np.linalg.eigvalsh(fim)
    return dict(crlb_pct=sd * 100.0, corr=corr, eig=eig,
                cond=float(eig[-1] / eig[0]))
