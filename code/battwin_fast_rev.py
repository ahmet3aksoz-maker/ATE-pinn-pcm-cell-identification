# battwin_fast.py with one added control.
#
# Differences from battwin_fast.py:
#   * --data-only zeroes all six governing-equation residual weights and
#     keeps the two data terms, giving a data-only network at identical
#     capacity, transforms and read-out.
#   * --collocation 0 is legal, so the data-only control trains on the
#     measurement locations alone.
# With neither flag the trainer behaves exactly as battwin_fast.py.

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Mathematically equivalent fast trainer for battwin_ext.py.

Reproduces DeepXDE's exact objective and optimisation sequence for this
problem while replacing the six per-output reverse-mode Jacobian calls by a
single forward-mode dual pass (all d(output)/dt tangents in one evaluation).

Equivalence with the DeepXDE path (battwin_ext.build_and_train):
  * identical network module and initialisation (dde.nn.FNN built under the
    same dde.config.set_random_seed), identical input/output transforms;
  * identical training set layout: train_x = [x_bc1; x_bc2; anchors] with
    anchors = [collocation pool; x_train]; residual losses on the anchor
    block only, data losses on the BC blocks (DeepXDE data.pde semantics);
  * identical loss: MSE per term, weights (wT, wV, 10x4, 20, 200);
  * identical optimisers: full-batch Adam(lr) for `iterations` steps, then
    torch.optim.LBFGS(lr=1, history 100, strong Wolfe, gtol 1e-8, ftol 0)
    chunked 1000 iterations per outer step exactly as DeepXDE does.

The equivalence is verified numerically by verify_equivalence.py (loss at
initialisation and after 20 Adam steps agree with the DeepXDE loop to
float64 round-off).
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd

import battwin_ext as B
from battwin_ext import (CFG, LOWER, UPPER, DESIGN_C_RATES, DESIGN_REYNOLDS,
                         ocv_linear, true_r0, true_r1, true_c1, true_h,
                         predict_heads, readout_point, export_dense)


def build_fast(csv_path, seed=42, n_collocation=20000, holdout=0.2,
               arch="shared"):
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

    geom = dde.geometry.Hypercube(LOWER.tolist(), UPPER.tolist())
    if n_collocation > 0:
        pool = geom.random_points(int(n_collocation * 3))
        pool = pool[pool[:, 0] <= 3600.0 / pool[:, 1]][:n_collocation]
        anchors = np.vstack([pool, x_train])
    else:
        anchors = x_train
    # DeepXDE layout: [bc1 pts; bc2 pts; anchors]
    train_x = np.vstack([x_train, x_train, anchors])
    n_bc1 = len(x_train)
    n_bc2 = len(x_train)
    res_beg = n_bc1 + n_bc2

    def as_t(a):
        return torch.as_tensor(a, dtype=torch.float64)

    lo_t, hi_t = as_t(LOWER), as_t(UPPER)

    def feature_transform(x):
        return 2.0 * (x - lo_t) / (hi_t - lo_t) - 1.0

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

    if arch == "invhard":
        class SplitNet(torch.nn.Module):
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

            def forward(self, xs):
                return torch.cat([self.state_net(xs),
                                  self.par_net(xs[:, 1:4])], dim=1)

        core = SplitNet().double()
    else:
        core = dde.nn.FNN([4] + [64] * 4 + [6], "tanh", "Glorot normal")
        core = core.double()
        # strip dde transform hooks; we apply transforms explicitly
        core.apply_feature_transform(lambda x: x)
        core.apply_output_transform(lambda x, y: y)

    def net_fn(x):
        xs = feature_transform(x)
        y = core(xs) if arch == "invhard" else core(xs)
        return output_transform(x, y)

    data = dict(train_x=train_x, x_train=x_train, t_train=t_train,
                v_train=v_train, res_beg=res_beg, n_bc1=n_bc1,
                test_idx=test_idx, df=df, x_all=x_all)
    return core, net_fn, data


def make_loss_fn(core, net_fn, data, physics_weight=1.0, arch="shared",
                 data_only=False):
    import torch

    train_x = torch.as_tensor(data["train_x"], dtype=torch.float64)
    t_train = torch.as_tensor(data["t_train"], dtype=torch.float64)
    v_train = torch.as_tensor(data["v_train"], dtype=torch.float64)
    res_beg = data["res_beg"]
    n_bc1 = data["n_bc1"]
    tangent = torch.zeros_like(train_x)
    tangent[:, 0] = 1.0
    invariant_arch = (arch == "invhard")

    if invariant_arch:
        weights = [physics_weight, physics_weight, 20.0, 200.0]
    else:
        weights = [physics_weight, physics_weight,
                   10.0, 10.0, 10.0, 10.0, 20.0, 200.0]
    if data_only:
        # Data-only control: identical architecture, hard output transforms and
        # data terms, every governing-equation residual removed -- both
        # state residuals and the four time-invariance residuals.
        weights = [0.0] * (len(weights) - 2) + weights[-2:]
    weights = torch.tensor(weights, dtype=torch.float64)

    x_np = data["train_x"]
    c_rate_np = x_np[:, 1:2]
    d_np = x_np[:, 3:4] * 1e-3
    r_in = CFG.d_cell / 2.0
    r_out = r_in + d_np
    v_out = np.pi * r_out ** 2 * (CFG.l_cell + 2.0 * d_np)
    v_in = np.pi * r_in ** 2 * CFG.l_cell
    c_th_np = CFG.m_cell * CFG.cp_cell + CFG.rho_pcm * (v_out - v_in) * CFG.cp_pcm_eff
    area_np = 2.0 * np.pi * r_out * CFG.l_cell + 2.0 * np.pi * r_out ** 2
    current_np = c_rate_np * CFG.cap_ah
    soc_np = 1.0 - c_rate_np * x_np[:, 0:1] / 3600.0
    ocv_np = CFG.ocv_0 + (CFG.ocv_1 - CFG.ocv_0) * soc_np

    c_th = torch.as_tensor(c_th_np, dtype=torch.float64)
    area = torch.as_tensor(area_np, dtype=torch.float64)
    current = torch.as_tensor(current_np, dtype=torch.float64)
    ocv_t = torch.as_tensor(ocv_np, dtype=torch.float64)

    fwd = torch.autograd.forward_ad

    def loss_components():
        with fwd.dual_level():
            x_dual = fwd.make_dual(train_x, tangent)
            y_dual = net_fn(x_dual)
            y, dy_dt = fwd.unpack_dual(y_dual)

        temp, v1 = y[:, 0:1], y[:, 1:2]
        r0, r1, c1, h = y[:, 2:3], y[:, 3:4], y[:, 4:5], y[:, 5:6]
        dt_dt = dy_dt[:, 0:1]
        dv1_dt = dy_dt[:, 1:2]

        rb = res_beg
        q_gen = current[rb:] ** 2 * r0[rb:] + v1[rb:] ** 2 / r1[rb:]
        q_conv = h[rb:] * area[rb:] * (temp[rb:] - CFG.t_inf)
        res_t = (c_th[rb:] * dt_dt[rb:] - q_gen + q_conv) / CFG.q_ref
        res_v = (dv1_dt[rb:] + v1[rb:] / (r1[rb:] * c1[rb:])
                 - current[rb:] / c1[rb:]) * CFG.tau_ref / CFG.v_ref
        comps = [torch.mean(res_t ** 2), torch.mean(res_v ** 2)]

        if not invariant_arch:
            for col, scale in ((2, CFG.r0_max), (3, CFG.r1_max),
                               (4, CFG.c1_max), (5, CFG.h_max)):
                r = dy_dt[rb:, col:col + 1] * CFG.t_max / scale
                comps.append(torch.mean(r ** 2))

        err_t = temp[:n_bc1] - t_train
        comps.append(torch.mean(err_t ** 2))
        v_term = ocv_t[n_bc1:rb] - current[n_bc1:rb] * r0[n_bc1:rb] \
            - v1[n_bc1:rb]
        err_v = v_term - v_train
        comps.append(torch.mean(err_v ** 2))
        return comps

    def loss_fn():
        comps = loss_components()
        total = sum(w * c for w, c in zip(weights, comps))
        return total, comps

    return loss_fn


def train_fast(csv_path, iterations=20000, lr=1e-3, seed=42,
               n_collocation=20000, holdout=0.2, outdir=".",
               physics_weight=1.0, arch="shared", lbfgs_iters=5000,
               display_every=1000, data_only=False):
    import torch

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    core, net_fn, data = build_fast(csv_path, seed, n_collocation, holdout,
                                    arch)
    loss_fn = make_loss_fn(core, net_fn, data, physics_weight, arch,
                           data_only)
    params = list(core.parameters())
    n_par = sum(p.numel() for p in params)
    os.makedirs(outdir, exist_ok=True)
    hist = []

    print(f"[fast] arch={arch}, params={n_par}, w_phys={physics_weight}, "
          f"seed={seed}, data_only={data_only}")
    t0 = time.time()
    opt = torch.optim.Adam(params, lr=lr)
    for it in range(iterations):
        opt.zero_grad()
        total, comps = loss_fn()
        total.backward()
        opt.step()
        if it % display_every == 0 or it == iterations - 1:
            hist.append([it] + [float(c) for c in comps])
            print(f"[adam {it:6d}] total {float(total):.4e}", flush=True)
    t_adam = time.time() - t0

    # ---- L-BFGS phase, DeepXDE chunking ----
    lopt = torch.optim.LBFGS(params, lr=1, max_iter=1000, max_eval=1250,
                             tolerance_grad=1e-8, tolerance_change=0,
                             history_size=100, line_search_fn="strong_wolfe")

    def closure():
        lopt.zero_grad()
        total, _ = loss_fn()
        total.backward()
        return total

    prev_n_iter = 0
    while prev_n_iter < lbfgs_iters:
        lopt.step(closure)
        n_iter = lopt.state_dict()["state"][0]["n_iter"]
        with torch.no_grad():
            total, comps = loss_fn()
        hist.append([iterations + n_iter] + [float(c) for c in comps])
        print(f"[lbfgs {n_iter:5d}] total {float(total):.4e}", flush=True)
        if prev_n_iter == n_iter - 1:
            break
        prev_n_iter = n_iter
    t_total = time.time() - t0
    print(f"[fast] wall: adam {t_adam:.0f} s, total {t_total:.0f} s")

    np.savetxt(os.path.join(outdir, "loss_history.csv"),
               np.array(hist), delimiter=",",
               header="step," + ",".join(f"c{i}" for i in
                                         range(len(hist[0]) - 1)))

    class ModelShim:
        """Duck-typed stand-in for dde.Model used by the read-out helpers."""

        def predict(self, x):
            import torch as _t
            with _t.no_grad():
                xt = _t.as_tensor(np.asarray(x, float), dtype=_t.float64)
                return net_fn(xt).numpy()

    model = ModelShim()

    # ---- scoring (identical to battwin_ext) ----
    df = data["df"]
    x_all = data["x_all"]
    test_idx = data["test_idx"]
    x_test = x_all[test_idx]
    pred = model.predict(x_test)
    t_clean = df["Tavg_clean"].to_numpy(float)[test_idx][:, None]
    v_clean = df["V_term_clean"].to_numpy(float)[test_idx][:, None]
    t_noisy = df["Tavg"].to_numpy(float)[test_idx][:, None]
    v_noisy = df["V_term"].to_numpy(float)[test_idx][:, None]
    soc = 1.0 - x_test[:, 1:2] * x_test[:, 0:1] / 3600.0
    current = x_test[:, 1:2] * CFG.cap_ah
    v_pred = ocv_linear(soc) - current * pred[:, 2:3] - pred[:, 1:2]

    rmse = dict(
        rmse_T_noisy=float(np.sqrt(np.mean((pred[:, 0:1] - t_noisy) ** 2))),
        rmse_V_noisy_mV=1e3 * float(np.sqrt(np.mean((v_pred - v_noisy) ** 2))),
        rmse_T_clean=float(np.sqrt(np.mean((pred[:, 0:1] - t_clean) ** 2))),
        rmse_V_clean_mV=1e3 * float(np.sqrt(np.mean((v_pred - v_clean) ** 2))),
    )
    print(f"[score] held-out vs noisy: T {rmse['rmse_T_noisy']:.3f} K, "
          f"V {rmse['rmse_V_noisy_mV']:.1f} mV")

    import torch as _t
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

    rows = []
    for c_rate in DESIGN_C_RATES:
        for re in DESIGN_REYNOLDS:
            for d_mm in (4.0, 6.0, 8.0):
                truth = dict(R0=true_r0(c_rate), R1=true_r1(c_rate),
                             C1=true_c1(c_rate), h=true_h(re, d_mm * 1e-3))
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

    summary = dict(seed=seed, arch=arch, physics_weight=physics_weight,
                   data_only=bool(data_only), n_collocation=int(n_collocation),
                   csv=csv_path, n_params=int(n_par), wall_s=t_total,
                   adam_s=t_adam, t_single_ms=dt_single * 1e3,
                   t_batch_us=dt_batch * 1e6, **rmse)
    for route in ("direct", "readout"):
        for k in ("R0", "R1", "C1", "h"):
            e = ident[f"{k}_{route}_err"].abs()
            summary[f"mape_{k}_{route}"] = float(e.mean())
            summary[f"worst_{k}_{route}"] = float(e.max())
    with open(os.path.join(outdir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                      for k, v in summary.items()}, indent=2))
    export_dense(model, outdir)

    # ---- extra artefacts: weights, parity, mid-Re read-out ----
    torch.save(core.state_dict(), os.path.join(outdir, "weights.pt"))
    pd.DataFrame(dict(T_meas=t_noisy[:, 0], T_pred=pred[:, 0],
                      V_meas=v_noisy[:, 0], V_pred=v_pred[:, 0])
                 ).to_csv(os.path.join(outdir, "parity.csv"), index=False)
    rows = []
    for c_rate in DESIGN_C_RATES:
        for re in (150.0, 300.0):
            for d_mm in (4.0, 6.0, 8.0):
                truth_h = true_h(re, d_mm * 1e-3)
                ro = readout_point(model, c_rate, re, d_mm)
                rows.append(dict(C_rate=c_rate, Reynolds=re,
                                 thickness=d_mm, h_true=truth_h,
                                 h_readout=ro["h"],
                                 h_err=100 * (ro["h"] - truth_h) / truth_h))
    pd.DataFrame(rows).to_csv(os.path.join(outdir, "midre_readout.csv"),
                              index=False)
    return model, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="camp.csv")
    ap.add_argument("--iterations", type=int, default=20000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--holdout", type=float, default=0.2)
    ap.add_argument("--collocation", type=int, default=20000)
    ap.add_argument("--outdir", default=".")
    ap.add_argument("--physics-weight", type=float, default=1.0)
    ap.add_argument("--arch", choices=("shared", "invhard"), default="shared")
    ap.add_argument("--lbfgs-iters", type=int, default=5000)
    ap.add_argument("--data-only", action="store_true",
                    help="drop every physics residual (data-only control)")
    args = ap.parse_args()
    train_fast(csv_path=args.csv, iterations=args.iterations, lr=args.lr,
               seed=args.seed, n_collocation=args.collocation,
               holdout=args.holdout, outdir=args.outdir,
               physics_weight=args.physics_weight, arch=args.arch,
               lbfgs_iters=args.lbfgs_iters, data_only=args.data_only)


if __name__ == "__main__":
    main()
