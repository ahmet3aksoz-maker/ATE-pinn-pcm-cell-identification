"""Collect the twelve named training runs and print the table rows."""
import json, os
import numpy as np, pandas as pd
import paths as P

R = P.RUNS

def get(name):
    p = f"{R}/{name}/summary.json"
    return json.load(open(p)) if os.path.exists(p) else None

def fmt_pm(vals, nd=2):
    v = np.array(vals, float)
    return f"{v.mean():.{nd}f} $\\pm$ {v.std(ddof=1):.{nd}f}"

print("=== availability ===")
for n in ("s42","s1","s2","s3","s7","ocv_nl","rc2","t2n","bias05","invhard","w100","s42full"):
    print(f"  {n:8s}", "OK" if get(n) else "--")

seeds = [get(n) for n in ("s42","s1","s2","s3","s7")]
if all(seeds):
    print("\n=== Table by discharge rate (mean +- std, 5 seeds) ===")
    per = []
    for n in ("s42","s1","s2","s3","s7"):
        d = pd.read_csv(f"{R}/{n}/identification.csv")
        per.append(d.assign(**{k: d[f"{k}_readout_err"].abs() for k in ("R0","R1","C1","h")})
                    .groupby("C_rate")[["R0","R1","C1","h"]].mean())
    st = np.stack([p.to_numpy() for p in per])
    for i, c in enumerate(per[0].index):
        print(f"{c:g}C  " + "  ".join(fmt_pm(st[:, i, k]) for k in range(4)))
    print("\n=== Table seeds (mean +- std, 5 seeds) ===")
    print("SEED_T :", fmt_pm([s["rmse_T_noisy"] for s in seeds], 3))
    print("SEED_V :", fmt_pm([s["rmse_V_noisy_mV"] for s in seeds], 1))
    for k in ("R0","R1","C1","h"):
        print(f"SEED_{k}:", fmt_pm([s[f"mape_{k}_readout"] for s in seeds]))
    print("direct-h across seeds:", [round(s["mape_h_direct"],1) for s in seeds])
    print("readout-h across seeds:", [round(s["mape_h_readout"],2) for s in seeds])
    print("T rmse:", [round(s["rmse_T_noisy"],3) for s in seeds])

nls = {t: json.load(open(f"{R}/nls_{t}/nls.json"))["aggregate"]
       for t in ("camp","camp_ocv","camp_rc2","camp_t2n","camp_bias")
       if os.path.exists(f"{R}/nls_{t}/nls.json")}

pairs = [("Matched (baseline)", "s42", "camp"),
         ("Nonlinear OCV", "ocv_nl", "camp_ocv"),
         ("Second RC branch", "rc2", "camp_rc2"),
         ("Two-node thermal", "t2n", "camp_t2n"),
         ("Temperature bias $+0.5$~K", "bias05", "camp_bias")]
print("\n=== Table mismatch rows (readout x4 | NLS x4) ===")
for label, rn, nt in pairs:
    s = get(rn); a = nls.get(nt)
    if s and a:
        ro = " & ".join(f"{s[f'mape_{k}_readout']:.2f}" for k in ("R0","R1","C1","h"))
        nl = " & ".join(f"{a[f'mape_{k}']:.2f}" for k in ("R0","R1","C1","h"))
        print(f"{label} & {ro} & {nl} \\\\")
    else:
        print(f"{label}: PENDING ({'run' if not s else ''}{' nls' if not a else ''})")

mid = {n: pd.read_csv(f"{R}/{n}/midre_readout.csv").h_err.abs()
       for n in ("s42","s1","s2","s3","s7")
       if os.path.exists(f"{R}/{n}/midre_readout.csv")}
if mid:
    print("\n=== mid-Re read-out of h at Re 150/300, seeded runs ===")
    for n, e in mid.items():
        print(f"  {n:8s} MAPE {e.mean():5.2f}  worst {e.max():5.1f}")
    print("  mean of the per-run MAPEs:", round(float(np.mean([e.mean() for e in mid.values()])),2),
          "| worst single point:", round(max(e.max() for e in mid.values()),1))
if os.path.exists(P.result("gp_interp.csv")):
    g = pd.read_csv(P.result("gp_interp.csv"))
    print("NLS+GP at the same points, MAPE:",
          {k: round(g[f"{k}_err"].abs().mean(),2) for k in ("R0","R1","C1","h")},
          "| worst h:", round(g.h_err.abs().max(),1))

iv = get("invhard")
if iv:
    print("\n=== invhard ===")
    print("params:", iv["n_params"], "| direct MAPEs:",
          {k: round(iv[f"mape_{k}_direct"],2) for k in ("R0","R1","C1","h")},
          "| readout MAPEs:",
          {k: round(iv[f"mape_{k}_readout"],2) for k in ("R0","R1","C1","h")},
          "| T rmse:", round(iv["rmse_T_noisy"],3))

w = get("w100")
if w:
    print("\n=== w100, direct heads under hundredfold physics weighting ===")
    print("direct MAPEs:", {k: round(w[f"mape_{k}_direct"],2) for k in ("R0","R1","C1","h")})

s42 = get("s42")
if s42:
    print("\n=== s42 ===")
    print(f"T RMSE {s42['rmse_T_noisy']:.3f} K | V {s42['rmse_V_noisy_mV']:.1f} mV")
    print("readout:", {k: round(s42[f'mape_{k}_readout'],2) for k in ("R0","R1","C1","h")})
    print("direct :", {k: round(s42[f'mape_{k}_direct'],2) for k in ("R0","R1","C1","h")})
    print("timing single ms:", round(s42["t_single_ms"],2), "| batch us:", round(s42["t_batch_us"],2),
          "| wall s:", round(s42["wall_s"]))
