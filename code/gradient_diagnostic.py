"""
Loss-imbalance diagnostic for the composite objective.

Two measurements, both taken on a converged seed-42 network and, for
contrast, on the same network at initialisation. The default weights are
those of runs/s42full, the rerun of the baseline configuration on other
hardware, which are the weights behind Table 12 and the imbalance figures
quoted with it. Any other run that shares the baseline architecture can be
named on the command line, for instance s42, the run of record.

Usage: python gradient_diagnostic.py [run]
Writes results/gradient_diagnostic.json for the default run and
results/gradient_diagnostic_<run>.json otherwise.

(a) Per-term gradient norms.  For each of the eight loss terms the
    two-norm of its gradient with respect to all 13,190 trainable weights
    is evaluated, weighted as it enters the objective.  The ratio between
    the largest and the smallest weighted norm is the gradient-imbalance
    measure of Wang, Teng and Perdikaris.

(b) Objective sensitivity to each identified parameter.  Each parameter
    field is perturbed multiplicatively by +/- 10 percent inside the
    residuals, with the state fields untouched, and the resulting relative
    rise of the total weighted objective is recorded.  A flat direction
    means the objective does not object to a wrong parameter, which is the
    conditioning statement the read-out is built to bypass.  The same
    test is repeated at 2, 5 and 20 percent to show that the rise is
    quadratic in the perturbation.
"""
import json, os, sys
import numpy as np
os.environ.setdefault("DDE_BACKEND", "pytorch")
import torch
import battwin_fast as F
from battwin_ext import CFG
import paths as P

TERMS = ["energy balance", "polarisation", "invariance R0", "invariance R1",
         "invariance C1", "invariance h", "temperature misfit",
         "voltage misfit"]
W = [1.0, 1.0, 10.0, 10.0, 10.0, 10.0, 20.0, 200.0]


def grad_norms(core, loss_fn):
    comps = loss_fn()[1]
    out = []
    params = [p for p in core.parameters() if p.requires_grad]
    for i, c in enumerate(comps):
        g = torch.autograd.grad(c, params, retain_graph=True,
                                allow_unused=True)
        n = torch.sqrt(sum((gi ** 2).sum() for gi in g if gi is not None))
        out.append(float(n))
    return out, [float(c) for c in comps]


def sensitivity(core, net_fn, data, physics_weight=1.0, eps=0.10):
    """Relative rise of the weighted objective under a +/-eps
    perturbation of each identified parameter field (10 percent by
    default)."""
    train_x = torch.as_tensor(data["train_x"], dtype=torch.float64)
    t_train = torch.as_tensor(data["t_train"], dtype=torch.float64)
    v_train = torch.as_tensor(data["v_train"], dtype=torch.float64)
    rb, n_bc1 = data["res_beg"], data["n_bc1"]
    x_np = data["train_x"]
    d_np = x_np[:, 3:4] * 1e-3
    r_in = CFG.d_cell / 2.0
    r_out = r_in + d_np
    v_out = np.pi * r_out ** 2 * (CFG.l_cell + 2.0 * d_np)
    v_in = np.pi * r_in ** 2 * CFG.l_cell
    c_th = torch.as_tensor(CFG.m_cell * CFG.cp_cell
                           + CFG.rho_pcm * (v_out - v_in) * CFG.cp_pcm_eff)
    area = torch.as_tensor(2.0 * np.pi * r_out * CFG.l_cell
                           + 2.0 * np.pi * r_out ** 2)
    current = torch.as_tensor(x_np[:, 1:2] * CFG.cap_ah)
    soc = 1.0 - x_np[:, 1:2] * x_np[:, 0:1] / 3600.0
    ocv = torch.as_tensor(CFG.ocv_0 + (CFG.ocv_1 - CFG.ocv_0) * soc)
    tangent = torch.zeros_like(train_x); tangent[:, 0] = 1.0
    fwd = torch.autograd.forward_ad
    with torch.no_grad():
        with fwd.dual_level():
            xd = fwd.make_dual(train_x, tangent)
            yd = net_fn(xd)
            y, dy = fwd.unpack_dual(yd)

    def total(scale):
        temp, v1 = y[:, 0:1], y[:, 1:2]
        r0 = y[:, 2:3] * scale[0]; r1 = y[:, 3:4] * scale[1]
        c1 = y[:, 4:5] * scale[2]; h = y[:, 5:6] * scale[3]
        dt_dt, dv1_dt = dy[:, 0:1], dy[:, 1:2]
        q_gen = current[rb:] ** 2 * r0[rb:] + v1[rb:] ** 2 / r1[rb:]
        q_conv = h[rb:] * area[rb:] * (temp[rb:] - CFG.t_inf)
        res_t = (c_th[rb:] * dt_dt[rb:] - q_gen + q_conv) / CFG.q_ref
        res_v = (dv1_dt[rb:] + v1[rb:] / (r1[rb:] * c1[rb:])
                 - current[rb:] / c1[rb:]) * CFG.tau_ref / CFG.v_ref
        comps = [torch.mean(res_t ** 2), torch.mean(res_v ** 2)]
        for col, sc in ((2, CFG.r0_max), (3, CFG.r1_max),
                        (4, CFG.c1_max), (5, CFG.h_max)):
            comps.append(torch.mean((dy[rb:, col:col + 1]
                                     * CFG.t_max / sc) ** 2))
        comps.append(torch.mean((temp[:n_bc1] - t_train) ** 2))
        v_term = ocv[n_bc1:rb] - current[n_bc1:rb] * r0[n_bc1:rb] - v1[n_bc1:rb]
        comps.append(torch.mean((v_term - v_train) ** 2))
        return float(sum(w * c for w, c in zip(W, comps)))

    base = total([1.0, 1.0, 1.0, 1.0])
    out = {}
    for k, name in enumerate(("R0", "R1", "C1", "h")):
        rises = []
        for factor in (1.0 + eps, 1.0 - eps):
            sc = [1.0, 1.0, 1.0, 1.0]; sc[k] = factor
            rises.append(100.0 * (total(sc) - base) / base)
        out[name] = dict(plus10=rises[0], minus10=rises[1],
                         mean=float(np.mean(rises)))
    return base, out


def main():
    run = sys.argv[1] if len(sys.argv) > 1 else "s42full"
    core, net_fn, data = F.build_fast(P.data("camp.csv"), seed=42,
                                      n_collocation=20000, holdout=0.2,
                                      arch="shared")
    loss_fn = F.make_loss_fn(core, net_fn, data, 1.0, "shared")

    res = {}
    gn0, c0 = grad_norms(core, loss_fn)
    base0, sens0 = sensitivity(core, net_fn, data)
    res["init"] = dict(grad=gn0, comps=c0, base=base0, sens=sens0)

    core.load_state_dict(torch.load(P.run(run, "weights.pt"),
                                    map_location="cpu"))
    gn1, c1 = grad_norms(core, loss_fn)
    base1, sens1 = sensitivity(core, net_fn, data)
    res["converged"] = dict(grad=gn1, comps=c1, base=base1, sens=sens1)

    print(f"\nweights of runs/{run}")
    for tag in ("init", "converged"):
        d = res[tag]
        wg = [w * g for w, g in zip(W, d["grad"])]
        d["weighted_grad"] = wg
        d["imbalance"] = max(wg) / min(wg)
        print(f"\n=== {tag} ===  total weighted loss {d['base']:.4e}"
              f"   imbalance {d['imbalance']:.1f}")
        for name, w, c, g, x in zip(TERMS, W, d["comps"], d["grad"], wg):
            print(f"  {name:20s} w={w:5.0f} L={c:.3e} |grad L|={g:.3e} "
                  f"w|grad L|={x:.3e}")
        print("  parameter sensitivity, percent rise of the objective "
              "under a 10 percent error")
        for k, v in d["sens"].items():
            print(f"    {k:3s} +10% {v['plus10']:9.4f}   "
                  f"-10% {v['minus10']:9.4f}   mean {v['mean']:9.4f}")
    print("\n=== converged, rise of the objective against the size of the "
          "perturbation ===")
    series = {e: sensitivity(core, net_fn, data, eps=e)[1]
              for e in (0.02, 0.05, 0.10, 0.20)}
    for e, sens in series.items():
        print(f"  {100 * e:4.0f} %  " + "  ".join(
            f"{k} {v['mean']:9.5f} (x{v['mean'] / series[0.02][k]['mean']:6.2f})"
            for k, v in sens.items()))
    out = P.result("gradient_diagnostic.json" if run == "s42full"
                   else f"gradient_diagnostic_{run}.json")
    json.dump(res, open(out, "w"), indent=2)
    print("\nwritten", out)


if __name__ == "__main__":
    main()
