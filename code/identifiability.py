"""Structural and practical identifiability of the four-parameter model.

Structural rank of the sensitivity matrix, Cramer-Rao bounds, parameter
correlations and conditioning on the campaign, the profile likelihood, and
the flatness of the misfit behind the ill-conditioning factor above two
thousand (Section 4.3).

Writes results/identifiability.json and four CSV tables.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

import paths as P  # noqa: E402

import revlib as R  # noqa: E402
from revlib import CFG, PARAM_NAMES  # noqa: E402

RESULTS = P.RESULTS
os.makedirs(RESULTS, exist_ok=True)

# A dense time grid is used for the structural statements, which concern the
# model rather than a particular sampling plan.  The practical statements are
# reported on the campaign's own sampling.
N_DENSE = 400


def dense_grid(c_rate):
    t_end = 3600.0 / c_rate
    return np.linspace(0.02 * t_end, 0.95 * t_end, N_DENSE)


def truth_at(c_rate, re, d_mm):
    return np.array([R.true_r0(c_rate), R.true_r1(c_rate), R.true_c1(c_rate),
                     R.true_h(re, d_mm * 1e-3)])


# --------------------------------------------------------------------------
# 1. structural identifiability: rank of the sensitivity matrix
# --------------------------------------------------------------------------

def structural():
    rows = []
    for c, re, d in R.DESIGN_POINTS:
        d_mm = d * 1e3
        tq = dense_grid(c)
        th = truth_at(c, re, d_mm)
        for channels, label in (("T", "temperature only"),
                                ("TV", "temperature and voltage")):
            j = R.log_sensitivity(c, d_mm, th, tq, channels)
            sv = np.linalg.svd(j, compute_uv=False)
            rank = int(np.sum(sv > sv[0] * 1e-10))
            rows.append(dict(C_rate=c, Reynolds=re, thickness=d_mm,
                             channels=label, rank=rank,
                             sv_ratio=float(sv[0] / sv[-1]),
                             **{f"sv{k}": float(sv[k]) for k in range(4)}))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RESULTS, "structural_rank.csv"), index=False)

    # the direction least constrained by temperature alone
    c, re, d_mm = 9.0, 200.0, 6.0
    tq = dense_grid(c)
    th = truth_at(c, re, d_mm)
    j_t = R.log_sensitivity(c, d_mm, th, tq, "T")
    _, sv, vt = np.linalg.svd(j_t)
    null_dir = vt[-1]
    summary = dict(
        rank_T=int(out[out.channels == "temperature only"]["rank"].min()),
        rank_TV=int(out[out.channels == "temperature and voltage"]["rank"].min()),
        sv_ratio_T_median=float(out[out.channels == "temperature only"]
                                ["sv_ratio"].median()),
        sv_ratio_TV_median=float(out[out.channels == "temperature and voltage"]
                                 ["sv_ratio"].median()),
        weakest_direction_T=dict(zip(PARAM_NAMES,
                                     [float(x) for x in null_dir])),
        weakest_sv_T=float(sv[-1]), leading_sv_T=float(sv[0]))
    return out, summary


# --------------------------------------------------------------------------
# 2. practical identifiability: CRLB, correlations, conditioning
# --------------------------------------------------------------------------

def practical(camp_csv):
    df = pd.read_csv(camp_csv)
    rows = []
    corr_stack = []
    for (c, re, d_mm), g in df.groupby(["C_rate", "Reynolds", "thickness"]):
        tq = np.sort(g["time"].to_numpy())
        th = truth_at(c, re, d_mm)
        j = R.log_sensitivity(c, d_mm, th, tq, "TV")
        fim = j.T @ j
        info = R.crlb_from_fim(fim)
        corr_stack.append(info["corr"])
        row = dict(C_rate=c, Reynolds=re, thickness=d_mm, n_samples=len(tq),
                   cond_fim=info["cond"])
        for k, name in enumerate(PARAM_NAMES):
            row[f"crlb_{name}"] = float(info["crlb_pct"][k])
            row[f"eig{k}"] = float(info["eig"][k])
        row["corr_R0R1"] = float(info["corr"][0, 1])
        row["corr_R1C1"] = float(info["corr"][1, 2])
        row["corr_R0h"] = float(info["corr"][0, 3])
        row["corr_C1h"] = float(info["corr"][2, 3])
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RESULTS, "crlb_campaign.csv"), index=False)
    corr_mean = np.mean(corr_stack, axis=0)
    summary = dict(
        crlb_mean={n: float(out[f"crlb_{n}"].mean()) for n in PARAM_NAMES},
        crlb_worst={n: float(out[f"crlb_{n}"].max()) for n in PARAM_NAMES},
        cond_fim_median=float(out["cond_fim"].median()),
        cond_fim_max=float(out["cond_fim"].max()),
        corr_mean=corr_mean.tolist(),
        corr_abs_max_offdiag=float(np.max(np.abs(corr_mean -
                                                 np.eye(4)))))
    return out, summary


# --------------------------------------------------------------------------
# 3. profile likelihood
# --------------------------------------------------------------------------

def profile_likelihood(camp_csv, points=((3.0, 100.0, 4.0),
                                         (6.0, 200.0, 6.0),
                                         (9.0, 400.0, 8.0)),
                       n_sigma=5.0, n_grid=41):
    """Profile the weighted least-squares objective in each parameter.

    At each grid value of one parameter the remaining three are re-optimised,
    which is what distinguishes a profile from a slice and what makes the
    result a statement about practical identifiability rather than about
    local curvature.  The grid for each parameter spans +/- n_sigma times its
    own Cramer-Rao standard deviation, so every parameter is profiled on the
    scale on which it is actually determined; a fixed relative span would be
    far too coarse for R0 and far too narrow for C1.

    Comparing the resulting 95 percent profile interval with the Cramer-Rao
    prediction tests the bound's own premise: the bound assumes the
    objective is quadratic in the parameters over the confidence region, and
    the profile shows directly whether it is.
    """
    from scipy.optimize import least_squares

    df = pd.read_csv(camp_csv)
    rows = []
    for (c, re, d_mm) in points:
        if not ((df.C_rate == c) & (df.Reynolds == re) &
                (df.thickness == d_mm)).any():
            continue
        g = df[(df.C_rate == c) & (df.Reynolds == re) &
               (df.thickness == d_mm)]
        tq = np.sort(g["time"].to_numpy())
        order = np.argsort(g["time"].to_numpy())
        t_meas = g["Tavg"].to_numpy()[order]
        v_meas = g["V_term"].to_numpy()[order]
        th0 = truth_at(c, re, d_mm)

        def resid_full(theta):
            t_sim, v_sim = R.measurement(c, d_mm, theta, tq)
            return np.concatenate([(t_sim - t_meas) / R.SIGMA_T,
                                   (v_sim - v_meas) / R.SIGMA_V])

        best = least_squares(resid_full, th0.copy(),
                             bounds=(R.BOUNDS_LO, R.BOUNDS_HI),
                             method="trf")
        s_min = float(2 * best.cost)

        j = R.log_sensitivity(c, d_mm, th0, tq, "TV")
        crlb = np.sqrt(np.diag(np.linalg.inv(j.T @ j)))   # relative, log scale

        for k, name in enumerate(PARAM_NAMES):
            span = float(min(0.8, n_sigma * crlb[k]))
            for f in np.exp(np.linspace(-span, span, n_grid)):
                fixed = th0[k] * f
                free = [i for i in range(4) if i != k]

                def resid_prof(x):
                    theta = th0.copy()
                    theta[k] = fixed
                    theta[free] = x
                    return resid_full(theta)

                sol = least_squares(resid_prof, best.x[free],
                                    bounds=(R.BOUNDS_LO[free],
                                            R.BOUNDS_HI[free]),
                                    method="trf")
                rows.append(dict(C_rate=c, Reynolds=re, thickness=d_mm,
                                 param=name, factor=float(f),
                                 rel_dev_pct=100.0 * (f - 1.0),
                                 crlb_pct=100.0 * float(crlb[k]),
                                 chi2=float(2 * sol.cost),
                                 dchi2=float(2 * sol.cost - s_min)))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RESULTS, "profile_likelihood.csv"), index=False)

    # 95 percent profile interval from the chi-square threshold, one degree
    # of freedom, Delta chi2 = 3.84.  The interval is read off by linear
    # interpolation of the profile, and reported as a half-width in units of
    # the Cramer-Rao standard deviation: 1.96 is what an exactly quadratic
    # objective would give.
    summary = {}
    for (c, re, d_mm, name), gg in out.groupby(["C_rate", "Reynolds",
                                                "thickness", "param"]):
        gg = gg.sort_values("rel_dev_pct")
        x = gg.rel_dev_pct.to_numpy()
        y = gg.dchi2.to_numpy()
        i_min = int(np.argmin(y))
        crlb_pct = float(gg.crlb_pct.iloc[0])

        def cross(side):
            if side == "lo":
                xs, ys = x[:i_min + 1][::-1], y[:i_min + 1][::-1]
            else:
                xs, ys = x[i_min:], y[i_min:]
            tgt = y[i_min] + 3.84
            for a in range(len(ys) - 1):
                if (ys[a] - tgt) * (ys[a + 1] - tgt) <= 0:
                    w = (tgt - ys[a]) / (ys[a + 1] - ys[a])
                    return float(xs[a] + w * (xs[a + 1] - xs[a])), False
            return float(xs[-1]), True

        lo, lo_open = cross("lo")
        hi, hi_open = cross("hi")
        summary[f"C{c:g}_Re{re:g}_d{d_mm:g}_{name}"] = dict(
            crlb_pct=crlb_pct, lo_pct=lo, hi_pct=hi,
            half_width_over_crlb=float(0.5 * (hi - lo) / crlb_pct),
            asymmetry=float((hi + lo) / (hi - lo)),
            truncated=bool(lo_open or hi_open))
    return out, summary


# --------------------------------------------------------------------------
# 4. the flatness factor
# --------------------------------------------------------------------------

def flatness(camp_csv, pert=0.10):
    """Relative rise of the misfit under a given relative parameter error.

    Mathematical and numerical evidence behind the ill-conditioning factor
    above two thousand.  Two independent routes are reported.

    (a) Direct perturbation of the weighted least-squares misfit on noise-free
        records, which is the deterministic quantity the manuscript's
        perturbation diagnostic measures.
    (b) The Gauss-Newton form, in which the same rise is
        delta^2 * e_k^T F e_k for a relative error delta in parameter k, so the
        ratio of flatness between two parameters is the ratio of the
        corresponding diagonal entries of the Fisher information in
        log-parameters.  Route (b) needs no simulation beyond the sensitivity
        matrix and shows that the factor is a property of the information
        matrix, not of the optimiser or of the network.
    """
    df = pd.read_csv(camp_csv)
    rows = []
    for (c, re, d_mm), g in df.groupby(["C_rate", "Reynolds", "thickness"]):
        tq = np.sort(g["time"].to_numpy())
        th = truth_at(c, re, d_mm)
        t_ref, v_ref = R.measurement(c, d_mm, th, tq)
        j = R.log_sensitivity(c, d_mm, th, tq, "TV")
        fim = j.T @ j
        # scale: the misfit a perfect model would still incur from noise
        s_noise = 2.0 * len(tq)
        row = dict(C_rate=c, Reynolds=re, thickness=d_mm)
        for k, name in enumerate(PARAM_NAMES):
            tp = th.copy()
            tp[k] *= (1.0 + pert)
            t_p, v_p = R.measurement(c, d_mm, tp, tq)
            s = float(np.sum(((t_p - t_ref) / R.SIGMA_T) ** 2
                             + ((v_p - v_ref) / R.SIGMA_V) ** 2))
            row[f"rise_{name}_pct"] = 100.0 * s / s_noise
            row[f"gn_{name}"] = float(np.log1p(pert) ** 2 * fim[k, k]
                                      * 100.0 / s_noise)
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RESULTS, "flatness.csv"), index=False)
    mean = {n: float(out[f"rise_{n}_pct"].mean()) for n in PARAM_NAMES}
    gn = {n: float(out[f"gn_{n}"].mean()) for n in PARAM_NAMES}
    summary = dict(pert=pert, rise_mean_pct=mean, gauss_newton_pct=gn,
                   ratio_R0_over_h=float(mean["R0"] / mean["h"]),
                   ratio_R0_over_h_gn=float(gn["R0"] / gn["h"]),
                   ratio_R0_over_C1=float(mean["R0"] / mean["C1"]))
    return out, summary


def main():
    camp = P.data("camp.csv")
    out = {}

    print("== structural identifiability ==")
    _, out["structural"] = structural()
    print(json.dumps(out["structural"], indent=2))

    print("\n== practical identifiability on the campaign ==")
    _, out["practical"] = practical(camp)
    print(json.dumps({k: v for k, v in out["practical"].items()
                      if k != "corr_mean"}, indent=2))
    print("mean correlation matrix (R0, R1, C1, h):")
    print(np.round(np.array(out["practical"]["corr_mean"]), 3))

    print("\n== flatness factor ==")
    _, out["flatness"] = flatness(camp)
    print(json.dumps(out["flatness"], indent=2))

    print("\n== profile likelihood ==")
    _, out["profile"] = profile_likelihood(camp)
    print(json.dumps(out["profile"], indent=2))

    with open(os.path.join(RESULTS, "identifiability.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print("\nwritten", os.path.join(RESULTS, "identifiability.json"))


if __name__ == "__main__":
    main()
