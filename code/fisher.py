"""Local identifiability (Cramer-Rao) analysis of the campaign."""
import numpy as np, pandas as pd, json
import battwin_ext as B
import paths as P
from battwin_ext import CFG, ocv_linear, true_r0, true_r1, true_c1, true_h, sim_lumped

df = pd.read_csv(P.data("camp.csv"))
rows = []
for (c, re, d_mm), g in df.groupby(["C_rate","Reynolds","thickness"]):
    tq = np.sort(g["time"].to_numpy())
    d = d_mm*1e-3
    th0 = np.array([true_r0(c), true_r1(c), true_c1(c), true_h(re, d)])
    cur = c*CFG.cap_ah
    soc = 1.0 - c*tq/3600.0
    def meas(th):
        T, V1 = sim_lumped(c, th[0], th[1], th[2], th[3], d, tq)
        V = ocv_linear(soc) - cur*th[0] - V1
        return np.concatenate([T/B.SIGMA_T, V/B.SIGMA_V])
    J = np.zeros((2*len(tq), 4))
    for k in range(4):
        dth = 0.005*th0[k]
        tp, tm = th0.copy(), th0.copy()
        tp[k] += dth; tm[k] -= dth
        J[:,k] = (meas(tp)-meas(tm))/(2*dth) * th0[k]   # d y / d ln(theta)
    F = J.T @ J
    crlb = np.sqrt(np.diag(np.linalg.inv(F))) * 100    # relative std %
    rows.append(dict(C_rate=c, Reynolds=re, thickness=d_mm,
                     crlb_R0=crlb[0], crlb_R1=crlb[1],
                     crlb_C1=crlb[2], crlb_h=crlb[3]))
out = pd.DataFrame(rows)
out.to_csv(P.result("fisher_crlb.csv"), index=False)
pd.set_option("display.width", 150)
print("== CRLB relative std (%) ==")
print("mean per C-rate:")
print(out.groupby("C_rate")[["crlb_R0","crlb_R1","crlb_C1","crlb_h"]].mean().round(3))
print("h CRLB by (d, Re), mean over C:")
print(out.pivot_table(index="thickness", columns="Reynolds", values="crlb_h").round(3))
print("C1 CRLB by C-rate, mean:", out.groupby("C_rate")["crlb_C1"].mean().round(2).to_dict())
print("aggregate:", {k: round(out[k].mean(),3) for k in ("crlb_R0","crlb_R1","crlb_C1","crlb_h")})
