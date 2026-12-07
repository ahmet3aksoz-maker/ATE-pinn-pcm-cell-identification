#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BATTwin extended -- full campaign, two-stage read-out, baselines, variants.

Reference training path (DeepXDE), campaign generator and read-out, covering
everything the article reports:

  * 4-rate campaign: C in {3,5,7,9}, 36 design points, 4320 samples (seed 42)
  * held-out voltage RMSE in addition to temperature RMSE
  * two-stage physics-projected read-out (OLS on polarisation + 1-D h match)
  * per-point nonlinear least-squares baseline (route 5)
  * physics x100 ablation (route 2) via --physics-weight
  * invariance-by-construction architecture (--arch invhard):
      parameter heads receive (C_rate, Re, d) only, no time input,
      the four invariance residuals are dropped
  * generator variants for model-mismatch studies (--gen-variant):
      paper     : linear OCV, 1-RC, single-node thermal  (as in the paper)
      ocv_nl    : cubic OCV  V(s)=3.20+1.60s-0.75s^2+0.15s^3 (identification
                  model keeps the linear OCV)
      rc2       : two RC branches (70% of R1 at tau=8 s, 30% at tau=90 s;
                  same total polarisation resistance)
      thermal2n : two-node core/surface thermal model, sensor on the surface
  * --bias-t B : add a constant bias B [K] to the measured temperature
  * inference timing (single query / batched)

Usage examples:
  python battwin_ext.py --generate --csv camp.csv
  python battwin_ext.py --train --csv camp.csv --seed 42 --outdir run_s42
  python battwin_ext.py --train --csv camp.csv --physics-weight 100 --outdir run_w100
  python battwin_ext.py --generate --gen-variant ocv_nl --csv camp_ocv.csv
  python battwin_ext.py --train --csv camp_ocv.csv --outdir run_ocv
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Physical constants
# --------------------------------------------------------------------------

class CFG:
    m_cell = 0.045
    cp_cell = 1040.0
    d_cell = 0.018
    l_cell = 0.065
    cap_ah = 2.5

    rho_pcm = 900.0
    cp_pcm_eff = 8000.0
    k_pcm = 0.25

    t_inf = 20.0

    t_max = 1200.0
    c_rate_lo = 3.0
    c_rate_hi = 9.0          # extended campaign: 3C..9C
    re_lo = 100.0
    re_hi = 400.0
    d_pcm_lo = 0.004
    d_pcm_hi = 0.008

    ocv_0 = 3.30
    ocv_1 = 4.20

    r0_a, r0_b = 0.026, 0.0008
    r1_a, r1_b = 0.014, 0.0005
    c1_a, c1_b = 2400.0, 60.0
    h_coeff, h_exp = 1.577, 0.6

    r0_min, r0_max = 0.005, 0.100
    r1_min, r1_max = 0.002, 0.060
    c1_min, c1_max = 200.0, 8000.0
    h_min, h_max = 2.0, 200.0
    dt_max = 80.0
    v1_max = 0.60

    q_ref = 10.0
    tau_ref = 30.0
    v_ref = 0.30


DESIGN_C_RATES = (3.0, 5.0, 7.0, 9.0)
DESIGN_REYNOLDS = (100.0, 200.0, 400.0)
DESIGN_THICKNESS = (0.004, 0.006, 0.008)

LOWER = np.array([0.0, CFG.c_rate_lo, CFG.re_lo, CFG.d_pcm_lo * 1e3])
UPPER = np.array([CFG.t_max, CFG.c_rate_hi, CFG.re_hi, CFG.d_pcm_hi * 1e3])

SIGMA_T = 0.30
SIGMA_V = 0.005


def pcm_mass(d):
    r_in = CFG.d_cell / 2.0
    r_out = r_in + d
    v_out = np.pi * r_out ** 2 * (CFG.l_cell + 2.0 * d)
    v_in = np.pi * r_in ** 2 * CFG.l_cell
    return CFG.rho_pcm * (v_out - v_in)


def thermal_capacitance(d):
    return CFG.m_cell * CFG.cp_cell + pcm_mass(d) * CFG.cp_pcm_eff


def outer_area(d):
    r_out = CFG.d_cell / 2.0 + d
    return 2.0 * np.pi * r_out * CFG.l_cell + 2.0 * np.pi * r_out ** 2


def ocv_linear(s):
    return CFG.ocv_0 + (CFG.ocv_1 - CFG.ocv_0) * s


def ocv_cubic(s):
    return 3.20 + 1.60 * s - 0.75 * s ** 2 + 0.15 * s ** 3


def true_r0(c):
    return CFG.r0_a + CFG.r0_b * c


def true_r1(c):
    return CFG.r1_a + CFG.r1_b * c


def true_c1(c):
    return CFG.c1_a - CFG.c1_b * c


def true_h(re, d):
    h_conv = CFG.h_coeff * re ** CFG.h_exp
    return 1.0 / (1.0 / h_conv + d / CFG.k_pcm)


# --------------------------------------------------------------------------
# Forward integrators (generator side)
# --------------------------------------------------------------------------

def rk4(rhs, y0, t_end, n_steps):
    dt = t_end / n_steps
    traj = np.zeros((n_steps + 1, len(y0)))
    traj[0] = y0
    for k in range(n_steps):
        y = traj[k]
        k1 = rhs(y)
        k2 = rhs(y + 0.5 * dt * k1)
        k3 = rhs(y + 0.5 * dt * k2)
        k4 = rhs(y + dt * k3)
        traj[k + 1] = y + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    return np.linspace(0.0, t_end, n_steps + 1), traj


def integrate_case(c_rate, re, d, variant="paper", n_steps=4000):
    """Return grid, (T_meas, V1_total) trajectories and the ground truth.

    For every variant the exported truth is the 1-RC / lumped parameter set
    the identification model is asked to recover; the generator dynamics
    differ per variant.
    """
    current = c_rate * CFG.cap_ah
    t_end = 3600.0 / c_rate
    r0, r1, c1 = true_r0(c_rate), true_r1(c_rate), true_c1(c_rate)
    h = true_h(re, d)
    c_th = thermal_capacitance(d)
    area = outer_area(d)

    if variant in ("paper", "ocv_nl"):
        def rhs(y):
            temp, v1 = y
            q = current ** 2 * r0 + v1 ** 2 / r1
            return np.array([(q - h * area * (temp - CFG.t_inf)) / c_th,
                             current / c1 - v1 / (r1 * c1)])
        grid, traj = rk4(rhs, np.array([CFG.t_inf, 0.0]), t_end, n_steps)
        t_meas, v1_tot = traj[:, 0], traj[:, 1]

    elif variant == "rc2":
        r1f, tau_f = 0.7 * r1, 8.0
        r1s, tau_s = 0.3 * r1, 90.0
        c1f, c1s = tau_f / r1f, tau_s / r1s

        def rhs(y):
            temp, v1f, v1s = y
            q = current ** 2 * r0 + v1f ** 2 / r1f + v1s ** 2 / r1s
            return np.array([(q - h * area * (temp - CFG.t_inf)) / c_th,
                             current / c1f - v1f / (r1f * c1f),
                             current / c1s - v1s / (r1s * c1s)])
        grid, traj = rk4(rhs, np.array([CFG.t_inf, 0.0, 0.0]), t_end, n_steps)
        t_meas, v1_tot = traj[:, 0], traj[:, 1] + traj[:, 2]

    elif variant == "thermal2n":
        c_core = CFG.m_cell * CFG.cp_cell
        c_surf = pcm_mass(d) * CFG.cp_pcm_eff
        r_mid = CFG.d_cell / 2.0 + 0.5 * d
        a_mid = 2.0 * np.pi * r_mid * CFG.l_cell
        r_cs = d / (CFG.k_pcm * a_mid)          # conduction through the jacket

        def rhs(y):
            t_c, t_s, v1 = y
            q = current ** 2 * r0 + v1 ** 2 / r1
            q_cs = (t_c - t_s) / r_cs
            return np.array([(q - q_cs) / c_core,
                             (q_cs - h * area * (t_s - CFG.t_inf)) / c_surf,
                             current / c1 - v1 / (r1 * c1)])
        grid, traj = rk4(rhs, np.array([CFG.t_inf, CFG.t_inf, 0.0]),
                         t_end, n_steps)
        t_meas, v1_tot = traj[:, 1], traj[:, 2]   # sensor on the surface

    else:
        raise ValueError(variant)

    return grid, t_meas, v1_tot, dict(r0=r0, r1=r1, c1=c1, h=h,
                                      c_th=c_th, area=area)


def generate_dataset(n_samples=4320, seed=42, path="camp.csv",
                     variant="paper", bias_t=0.0):
    rng = np.random.default_rng(seed)
    combos = [(c, re, d) for c in DESIGN_C_RATES
              for re in DESIGN_REYNOLDS for d in DESIGN_THICKNESS]
    per_combo = max(2, n_samples // len(combos))
    ocv_fun = ocv_cubic if variant == "ocv_nl" else ocv_linear

    frames = []
    for c_rate, re, d in combos:
        grid, t_traj, v1_traj, par = integrate_case(c_rate, re, d, variant)
        t_end = grid[-1]
        u = rng.random(per_combo) ** 1.4
        t_samp = np.sort(u * t_end)
        temp = np.interp(t_samp, grid, t_traj)
        v1 = np.interp(t_samp, grid, v1_traj)
        soc = 1.0 - c_rate * t_samp / 3600.0
        current = c_rate * CFG.cap_ah
        v_term = ocv_fun(soc) - current * par["r0"] - v1

        frames.append(pd.DataFrame({
            "time": t_samp,
            "C_rate": np.full(per_combo, c_rate),
            "Reynolds": np.full(per_combo, re),
            "thickness": np.full(per_combo, d * 1e3),
            "Tavg": temp + rng.normal(0.0, SIGMA_T, per_combo) + bias_t,
            "Tavg_clean": temp,
            "V_term": v_term + rng.normal(0.0, SIGMA_V, per_combo),
            "V_term_clean": v_term,
            "V1_true": v1,
            "SOC": soc,
            "R0_true": np.full(per_combo, par["r0"]),
            "R1_true": np.full(per_combo, par["r1"]),
            "C1_true": np.full(per_combo, par["c1"]),
            "h_true": np.full(per_combo, par["h"]),
            "C_th": np.full(per_combo, par["c_th"]),
            "A_out": np.full(per_combo, par["area"]),
        }))

    df = pd.concat(frames, ignore_index=True)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df.to_csv(path, index=False)
    print(f"[generate:{variant}] {path}: {len(df)} rows, "
          f"{len(combos)} points, bias_t={bias_t}")
    print(f"[generate] T {df.Tavg.min():.1f}..{df.Tavg.max():.1f} C | "
          f"V {df.V_term.min():.2f}..{df.V_term.max():.2f} V | "
          f"h {df.h_true.min():.1f}..{df.h_true.max():.1f} | "
          f"Cth {df.C_th.min():.0f}..{df.C_th.max():.0f}")
    return df


# --------------------------------------------------------------------------
# Identification-side forward model (always the 1-RC lumped 'paper' model)
# --------------------------------------------------------------------------

def sim_lumped(c_rate, r0, r1, c1, h, d, t_grid):
    """RK4 of the lumped identification model on an arbitrary time grid."""
    current = c_rate * CFG.cap_ah
    c_th = thermal_capacitance(d)
    area = outer_area(d)

    def rhs(y):
        temp, v1 = y
        q = current ** 2 * r0 + v1 ** 2 / r1
        return np.array([(q - h * area * (temp - CFG.t_inf)) / c_th,
                         current / c1 - v1 / (r1 * c1)])

    t_end = t_grid[-1]
    n = 2000
    grid, traj = rk4(rhs, np.array([CFG.t_inf, 0.0]), t_end, n)
    t_i = np.interp(t_grid, grid, traj[:, 0])
    v1_i = np.interp(t_grid, grid, traj[:, 1])
    return t_i, v1_i


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------

def build_and_train(csv_path, iterations=20000, lr=1e-3, seed=42,
                    n_collocation=20000, holdout=0.2, outdir=".",
                    physics_weight=1.0, arch="shared", lbfgs_iters=5000):
    os.environ.setdefault("DDE_BACKEND", "pytorch")
    import torch
    import deepxde as dde

    dde.config.set_default_float("float64")
    dde.config.set_random_seed(seed)
    rng = np.random.default_rng(seed)

    df = pd.read_csv(csv_path)
    x_all = df[["time", "C_rate", "Reynolds", "thickness"]].to_numpy(float)
    idx = rng.permutation(len(df))
    n_test = int(holdout * len(df))
    test_idx, train_idx = idx[:n_test], idx[n_test:]

    x_train = x_all[train_idx]
    t_train = df["Tavg"].to_numpy(float)[train_idx][:, None]
    v_train = df["V_term"].to_numpy(float)[train_idx][:, None]
    x_test = x_all[test_idx]
    t_test = df["Tavg_clean"].to_numpy(float)[test_idx][:, None]
    v_test = df["V_term_clean"].to_numpy(float)[test_idx][:, None]
    t_test_noisy = df["Tavg"].to_numpy(float)[test_idx][:, None]
    v_test_noisy = df["V_term"].to_numpy(float)[test_idx][:, None]

    geom = dde.geometry.Hypercube(LOWER.tolist(), UPPER.tolist())
    pool = geom.random_points(int(n_collocation * 3))
    pool = pool[pool[:, 0] <= 3600.0 / pool[:, 1]][:n_collocation]
    anchors = np.vstack([pool, x_train])

    def as_t(arr, ref):
        return torch.as_tensor(arr, dtype=ref.dtype, device=ref.device)

    def geometry_terms(x):
        d = x[:, 3:4] * 1e-3
        r_in = CFG.d_cell / 2.0
        r_out = r_in + d
        v_out = np.pi * r_out ** 2 * (CFG.l_cell + 2.0 * d)
        v_in = np.pi * r_in ** 2 * CFG.l_cell
        c_th = CFG.m_cell * CFG.cp_cell + CFG.rho_pcm * (v_out - v_in) * CFG.cp_pcm_eff
        area = 2.0 * np.pi * r_out * CFG.l_cell + 2.0 * np.pi * r_out ** 2
        return c_th, area

    invariant_arch = (arch == "invhard")

    def pde(x, y):
        c_rate = x[:, 1:2]
        temp, v1 = y[:, 0:1], y[:, 1:2]
        r0, r1, c1, h = y[:, 2:3], y[:, 3:4], y[:, 4:5], y[:, 5:6]
        current = c_rate * CFG.cap_ah
        c_th, area = geometry_terms(x)

        dt_dt = dde.grad.jacobian(y, x, i=0, j=0)
        dv1_dt = dde.grad.jacobian(y, x, i=1, j=0)

        q_gen = current ** 2 * r0 + v1 ** 2 / r1
        q_conv = h * area * (temp - CFG.t_inf)
        res_thermal = (c_th * dt_dt - q_gen + q_conv) / CFG.q_ref
        res_voltage = (dv1_dt + v1 / (r1 * c1) - current / c1) \
            * CFG.tau_ref / CFG.v_ref
        out = [res_thermal, res_voltage]

        if not invariant_arch:
            for comp, scale in ((2, CFG.r0_max), (3, CFG.r1_max),
                                (4, CFG.c1_max), (5, CFG.h_max)):
                d_dt = dde.grad.jacobian(y, x, i=comp, j=0)
                out.append(d_dt * CFG.t_max / scale)
        return out

    def feature_transform(x):
        lo, hi = as_t(LOWER, x), as_t(UPPER, x)
        return 2.0 * (x - lo) / (hi - lo) - 1.0

    def scaled(raw, lo, hi):
        return lo + (hi - lo) * torch.sigmoid(raw)

    def output_transform(x, y):
        ramp = 1.0 - torch.exp(-x[:, 0:1] / 10.0)
        temp = CFG.t_inf + CFG.dt_max * torch.sigmoid(y[:, 0:1]) * ramp
        v1 = CFG.v1_max * torch.tanh(y[:, 1:2]) * ramp
        r0 = scaled(y[:, 2:3], CFG.r0_min, CFG.r0_max)
        r1 = scaled(y[:, 3:4], CFG.r1_min, CFG.r1_max)
        c1 = scaled(y[:, 4:5], CFG.c1_min, CFG.c1_max)
        h = scaled(y[:, 5:6], CFG.h_min, CFG.h_max)
        return torch.cat([temp, v1, r0, r1, c1, h], dim=1)

    bcs = [dde.icbc.PointSetBC(x_train, t_train, component=0)]

    def terminal_voltage(x, y, _):
        soc = 1.0 - x[:, 1:2] * x[:, 0:1] / 3600.0
        current = x[:, 1:2] * CFG.cap_ah
        ocv_v = CFG.ocv_0 + (CFG.ocv_1 - CFG.ocv_0) * soc
        return ocv_v - current * y[:, 2:3] - y[:, 1:2]

    bcs.append(dde.icbc.PointSetOperatorBC(x_train, v_train, terminal_voltage))

    if invariant_arch:
        weights = [physics_weight, physics_weight, 20.0, 200.0]
    else:
        weights = [physics_weight, physics_weight,
                   10.0, 10.0, 10.0, 10.0, 20.0, 200.0]

    data = dde.data.PDE(geom, pde, bcs, num_domain=0, num_boundary=0,
                        anchors=anchors)

    if invariant_arch:
        class SplitNet(dde.nn.pytorch.NN):
            """States from (t,C,Re,d); parameters from (C,Re,d) only."""

            def __init__(self):
                super().__init__()
                act = torch.nn.Tanh()

                def mlp(n_in, n_out, width, depth):
                    layers, last = [], n_in
                    for _ in range(depth):
                        layers += [torch.nn.Linear(last, width), act]
                        last = width
                    layers += [torch.nn.Linear(last, n_out)]
                    m = torch.nn.Sequential(*layers)
                    for mod in m:
                        if isinstance(mod, torch.nn.Linear):
                            torch.nn.init.xavier_normal_(mod.weight)
                            torch.nn.init.zeros_(mod.bias)
                    return m

                self.state_net = mlp(4, 2, 64, 4)
                self.par_net = mlp(3, 4, 48, 3)

            def forward(self, inputs):
                x = inputs
                if self._input_transform is not None:
                    x = self._input_transform(x)
                y = torch.cat([self.state_net(x), self.par_net(x[:, 1:4])],
                              dim=1)
                if self._output_transform is not None:
                    y = self._output_transform(inputs, y)
                return y

        net = SplitNet()
    else:
        net = dde.nn.FNN([4] + [64] * 4 + [6], "tanh", "Glorot normal")

    net.apply_feature_transform(feature_transform)
    net.apply_output_transform(output_transform)

    model = dde.Model(data, net)
    n_par = sum(p.numel() for p in net.parameters())
    print(f"[train] arch={arch}, trainable parameters: {n_par}")

    t0 = time.time()
    model.compile("adam", lr=lr, loss_weights=weights)
    model.train(iterations=iterations, display_every=1000)
    t_adam = time.time() - t0

    dde.optimizers.config.set_LBFGS_options(maxiter=lbfgs_iters)
    model.compile("L-BFGS", loss_weights=weights)
    losshistory, train_state = model.train()
    t_total = time.time() - t0
    print(f"[train] wall time: adam {t_adam:.0f} s, total {t_total:.0f} s")

    dde.saveplot(losshistory, train_state, issave=True, isplot=False,
                 output_dir=outdir)

    # ---------------- forward scoring ----------------
    pred = model.predict(x_test)
    soc = 1.0 - x_test[:, 1:2] * x_test[:, 0:1] / 3600.0
    current = x_test[:, 1:2] * CFG.cap_ah
    v_pred = ocv_linear(soc) - current * pred[:, 2:3] - pred[:, 1:2]
    rmse_t_clean = float(np.sqrt(np.mean((pred[:, 0:1] - t_test) ** 2)))
    rmse_v_clean = float(np.sqrt(np.mean((v_pred - v_test) ** 2)))
    rmse_t_noisy = float(np.sqrt(np.mean((pred[:, 0:1] - t_test_noisy) ** 2)))
    rmse_v_noisy = float(np.sqrt(np.mean((v_pred - v_test_noisy) ** 2)))
    print(f"[score] held-out RMSE vs noisy: T {rmse_t_noisy:.3f} K, "
          f"V {rmse_v_noisy * 1e3:.1f} mV")
    print(f"[score] held-out RMSE vs clean: T {rmse_t_clean:.3f} K, "
          f"V {rmse_v_clean * 1e3:.1f} mV")

    # ---------------- inference timing ----------------
    xq1 = x_test[:1]
    for _ in range(10):
        model.predict(xq1)
    t1 = time.time()
    for _ in range(200):
        model.predict(xq1)
    dt_single = (time.time() - t1) / 200
    xqb = x_test[:864]
    for _ in range(3):
        model.predict(xqb)
    t2 = time.time()
    for _ in range(20):
        model.predict(xqb)
    dt_batch = (time.time() - t2) / 20 / len(xqb)
    print(f"[timing] single query {dt_single * 1e3:.2f} ms, "
          f"batched {dt_batch * 1e6:.2f} us/point")

    # ---------------- routes 1 and 3 ----------------
    df_all = pd.read_csv(csv_path)
    rows = []
    for c_rate in DESIGN_C_RATES:
        for re in DESIGN_REYNOLDS:
            for d_mm in (4.0, 6.0, 8.0):
                truth = dict(R0=true_r0(c_rate), R1=true_r1(c_rate),
                             C1=true_c1(c_rate),
                             h=true_h(re, d_mm * 1e-3))
                direct = predict_heads(model, c_rate, re, d_mm)
                ro = readout_point(model, c_rate, re, d_mm)
                row = dict(C_rate=c_rate, Reynolds=re, thickness=d_mm)
                for k in ("R0", "R1", "C1", "h"):
                    row[f"{k}_true"] = truth[k]
                    row[f"{k}_direct"] = direct[k]
                    row[f"{k}_readout"] = ro[k]
                    row[f"{k}_direct_err"] = 100 * (direct[k] - truth[k]) / truth[k]
                    row[f"{k}_readout_err"] = 100 * (ro[k] - truth[k]) / truth[k]
                rows.append(row)
    ident = pd.DataFrame(rows)
    ident.to_csv(os.path.join(outdir, "identification.csv"), index=False)

    summary = dict(
        seed=seed, arch=arch, physics_weight=physics_weight,
        csv=csv_path, n_params=int(n_par),
        wall_s=t_total, adam_s=t_adam,
        rmse_T_noisy=rmse_t_noisy, rmse_V_noisy_mV=rmse_v_noisy * 1e3,
        rmse_T_clean=rmse_t_clean, rmse_V_clean_mV=rmse_v_clean * 1e3,
        t_single_ms=dt_single * 1e3, t_batch_us=dt_batch * 1e6,
    )
    for route in ("direct", "readout"):
        for k in ("R0", "R1", "C1", "h"):
            e = ident[f"{k}_{route}_err"].abs()
            summary[f"mape_{k}_{route}"] = float(e.mean())
            summary[f"worst_{k}_{route}"] = float(e.max())
    with open(os.path.join(outdir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                      for k, v in summary.items()}, indent=2))

    # dense predictions for figures (baseline seed only needs them,
    # cheap enough to always export)
    export_dense(model, outdir)
    return model, summary


def predict_heads(model, c_rate, re, d_mm):
    t_end = 3600.0 / c_rate
    tq = np.linspace(0.05 * t_end, 0.95 * t_end, 25)
    xq = np.column_stack([tq, np.full_like(tq, c_rate),
                          np.full_like(tq, re), np.full_like(tq, d_mm)])
    p = model.predict(xq).mean(axis=0)
    return dict(R0=p[2], R1=p[3], C1=p[4], h=p[5])


def readout_point(model, c_rate, re, d_mm, n_grid=400):
    """Two-stage physics-projected read-out at one operating point."""
    t_end = 3600.0 / c_rate
    tq = np.linspace(0.02 * t_end, 0.95 * t_end, n_grid)
    xq = np.column_stack([tq, np.full_like(tq, c_rate),
                          np.full_like(tq, re), np.full_like(tq, d_mm)])
    p = model.predict(xq)
    t_hat, v1_hat = p[:, 0], p[:, 1]
    r0_hat = float(p[:, 2].mean())          # stage 0: voltage-identified head

    current = c_rate * CFG.cap_ah
    dv1 = np.gradient(v1_hat, tq)
    # OLS in (beta1, beta2): dv1/dt = beta1 * I - beta2 * v1
    a_mat = np.column_stack([np.full_like(tq, current), -v1_hat])
    beta, *_ = np.linalg.lstsq(a_mat, dv1, rcond=None)
    c1_hat = float(1.0 / beta[0])
    r1_hat = float(beta[0] / beta[1])

    from scipy.optimize import minimize_scalar

    def cost(h):
        t_sim, _ = sim_lumped(c_rate, r0_hat, r1_hat, c1_hat, h,
                              d_mm * 1e-3, tq)
        return float(np.mean((t_sim - t_hat) ** 2))

    res = minimize_scalar(cost, bounds=(CFG.h_min, CFG.h_max),
                          method="bounded",
                          options=dict(xatol=1e-3))
    return dict(R0=r0_hat, R1=r1_hat, C1=c1_hat, h=float(res.x))


def export_dense(model, outdir):
    """Dense state fields at Re=200, d=6 mm for the response figures."""
    out = {}
    for c_rate in DESIGN_C_RATES:
        t_end = 3600.0 / c_rate
        tq = np.linspace(0.0, t_end, 400)
        xq = np.column_stack([tq, np.full_like(tq, c_rate),
                              np.full_like(tq, 200.0),
                              np.full_like(tq, 6.0)])
        p = model.predict(xq)
        out[str(c_rate)] = dict(t=tq.tolist(), T=p[:, 0].tolist(),
                                V1=p[:, 1].tolist())
    with open(os.path.join(outdir, "dense_fields.json"), "w") as fh:
        json.dump(out, fh)


# --------------------------------------------------------------------------
# Per-point nonlinear least squares (route 5) -- no training involved
# --------------------------------------------------------------------------

def nls_baseline(csv_path, out_json):
    from scipy.optimize import least_squares
    df = pd.read_csv(csv_path)
    rows = []
    for (c_rate, re, d_mm), g in df.groupby(["C_rate", "Reynolds",
                                             "thickness"]):
        tq = g["time"].to_numpy()
        order = np.argsort(tq)
        tq = tq[order]
        t_meas = g["Tavg"].to_numpy()[order]
        v_meas = g["V_term"].to_numpy()[order]
        current = c_rate * CFG.cap_ah
        soc = 1.0 - c_rate * tq / 3600.0

        def resid(theta):
            r0, r1, c1, h = theta
            t_sim, v1_sim = sim_lumped(c_rate, r0, r1, c1, h,
                                       d_mm * 1e-3, tq)
            v_sim = ocv_linear(soc) - current * r0 - v1_sim
            return np.concatenate([(t_sim - t_meas) / SIGMA_T,
                                   (v_sim - v_meas) / SIGMA_V])

        x0 = np.array([0.03, 0.02, 2000.0, 20.0])
        lb = [CFG.r0_min, CFG.r1_min, CFG.c1_min, CFG.h_min]
        ub = [CFG.r0_max, CFG.r1_max, CFG.c1_max, CFG.h_max]
        sol = least_squares(resid, x0, bounds=(lb, ub), method="trf")
        truth = (true_r0(c_rate), true_r1(c_rate), true_c1(c_rate),
                 true_h(re, d_mm * 1e-3))
        errs = [100 * (sol.x[k] - truth[k]) / truth[k] for k in range(4)]
        rows.append(dict(C_rate=c_rate, Reynolds=re, thickness=d_mm,
                         R0=sol.x[0], R1=sol.x[1], C1=sol.x[2], h=sol.x[3],
                         R0_err=errs[0], R1_err=errs[1], C1_err=errs[2],
                         h_err=errs[3]))
    out = pd.DataFrame(rows)
    agg = {f"mape_{k}": float(out[f"{k}_err"].abs().mean())
           for k in ("R0", "R1", "C1", "h")}
    agg.update({f"worst_{k}": float(out[f"{k}_err"].abs().max())
                for k in ("R0", "R1", "C1", "h")})
    with open(out_json, "w") as fh:
        json.dump(dict(points=out.to_dict("records"), aggregate=agg), fh,
                  indent=2)
    print("[nls]", json.dumps(agg, indent=2))
    return out, agg


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--nls", action="store_true")
    ap.add_argument("--csv", default="camp.csv")
    ap.add_argument("--samples", type=int, default=4320)
    ap.add_argument("--iterations", type=int, default=20000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--holdout", type=float, default=0.2)
    ap.add_argument("--collocation", type=int, default=20000)
    ap.add_argument("--outdir", default=".")
    ap.add_argument("--physics-weight", type=float, default=1.0)
    ap.add_argument("--lbfgs-iters", type=int, default=5000)
    ap.add_argument("--arch", choices=("shared", "invhard"),
                    default="shared")
    ap.add_argument("--gen-variant",
                    choices=("paper", "ocv_nl", "rc2", "thermal2n"),
                    default="paper")
    ap.add_argument("--bias-t", type=float, default=0.0)
    ap.add_argument("--gen-seed", type=int, default=42,
                    help="seed of the data generator (kept fixed across "
                         "training seeds)")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    if args.generate:
        generate_dataset(n_samples=args.samples, seed=args.gen_seed,
                         path=args.csv, variant=args.gen_variant,
                         bias_t=args.bias_t)
    if args.train:
        build_and_train(csv_path=args.csv, iterations=args.iterations,
                        lr=args.lr, seed=args.seed,
                        n_collocation=args.collocation,
                        holdout=args.holdout, outdir=args.outdir,
                        physics_weight=args.physics_weight, arch=args.arch,
                        lbfgs_iters=args.lbfgs_iters)
    if args.nls:
        nls_baseline(args.csv, os.path.join(args.outdir, "nls.json"))


if __name__ == "__main__":
    main()
