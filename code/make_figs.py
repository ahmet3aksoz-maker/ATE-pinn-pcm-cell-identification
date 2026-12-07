"""Regenerate the data figures of the article from one training run.

Output file and the figure of the article it corresponds to:
  fig2_dataset.png      Figure 2      fig6_parammaps.png   Figure 8
  fig3_convergence.png  Figure 3      fig7_transient.png   Figure 9
  fig4_forward.png      Figure 4      fig8_hmap.png        Figure 10
  fig5_inverse.png      Figure 7

Usage: python make_figs.py [output folder] [run folder]
The defaults are figs/ and runs/s42, the run of record.
"""
import json, os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import battwin_ext as B
import paths as P
from battwin_ext import CFG, true_r0, true_r1, true_c1, true_h, ocv_linear

CB = ['#0173B2', '#DE8F05', '#029E73', '#CC78BC']
RATE_C = {3.0: '#0173B2', 5.0: '#029E73', 7.0: '#DE8F05', 9.0: '#CC78BC'}
D_C = {4.0: '#029E73', 6.0: '#DE8F05', 8.0: '#CC78BC'}
plt.rcParams.update({'font.size': 13, 'axes.titlesize': 15,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.alpha': 0.3,
                     'figure.dpi': 200, 'savefig.dpi': 200})
OUT = sys.argv[1] if len(sys.argv) > 1 else P.FIGS
RUN = sys.argv[2] if len(sys.argv) > 2 else P.run("s42")
os.makedirs(OUT, exist_ok=True)
camp = pd.read_csv(P.data("camp.csv"))

def truth_traj(c, re, d):
    grid, T, V1, par = B.integrate_case(c, re, d, "paper")
    return grid, T, V1

# ---------------- fig2 ----------------
fig, ax = plt.subplots(2, 2, figsize=(10.2, 7.7))
a = ax[0, 0]
for c in (3., 5., 7., 9.):
    g, T, _ = truth_traj(c, 200., 0.006)
    a.plot(g/60, T, color=RATE_C[c], lw=2.2, label=f"{int(c)}C")
    s = camp[(camp.C_rate==c)&(camp.Reynolds==200)&(camp.thickness==6)]
    a.plot(s.time/60, s.Tavg, '.', color=RATE_C[c], ms=3, alpha=0.35)
a.set_xlabel("Time (min)"); a.set_ylabel("Cell temperature (°C)")
a.set_title("(a) Thermal response, Re = 200, $d_{PCM}$ = 6 mm", loc="left")
a.legend(ncol=2, frameon=False)
b = ax[0, 1]
for c in (3., 5., 7., 9.):
    g, T, V1 = truth_traj(c, 200., 0.006)
    soc = 1 - c*g/3600; cur = c*CFG.cap_ah
    v = ocv_linear(soc) - cur*true_r0(c) - V1
    b.plot(soc, v, color=RATE_C[c], lw=2.2, label=f"{int(c)}C")
    s = camp[(camp.C_rate==c)&(camp.Reynolds==200)&(camp.thickness==6)]
    b.plot(s.SOC, s.V_term, '.', color=RATE_C[c], ms=3, alpha=0.35)
b.set_xlim(1.02, -0.02); b.set_xlabel("State of charge (–)")
b.set_ylabel("Terminal voltage (V)")
b.set_title("(b) Electrical response", loc="left")
b.legend(ncol=2, frameon=False)
c_ = ax[1, 0]
res = np.linspace(100, 400, 200)
for d in (4., 6., 8.):
    c_.plot(res, [true_h(r, d*1e-3) for r in res], color=D_C[d], lw=2.2,
            label=f"$d_{{PCM}}$ = {int(d)} mm")
    c_.plot([100,200,400], [true_h(r, d*1e-3) for r in (100,200,400)], 's',
            color=D_C[d], ms=6)
c_.set_xlabel("Reynolds number (–)")
c_.set_ylabel("$h_{eff}$ (W m$^{-2}$ K$^{-1}$)")
c_.set_title("(c) Effective heat-transfer coefficient", loc="left")
c_.legend(frameon=False)
d_ = ax[1, 1]
for d in (4., 6., 8.):
    pk = []
    for c in (3., 5., 7., 9.):
        g, T, _ = truth_traj(c, 200., d*1e-3)
        pk.append(T.max())
    d_.plot([3,5,7,9], pk, 'o-', color=D_C[d], lw=2.2, ms=8,
            label=f"$d_{{PCM}}$ = {int(d)} mm")
d_.set_xticks([3,5,7,9]); d_.set_xlabel("Discharge rate (C)")
d_.set_ylabel("Peak temperature (°C)")
d_.set_title("(d) Peak temperature at Re = 200", loc="left")
d_.legend(frameon=False)
fig.tight_layout(); fig.savefig(f"{OUT}/fig2_dataset.png"); plt.close(fig)
print("fig2 done")

if not os.path.exists(f"{RUN}/summary.json"):
    print("run outputs not ready; stopping after fig2"); sys.exit(0)

summ = json.load(open(f"{RUN}/summary.json"))
ident = pd.read_csv(f"{RUN}/identification.csv")
dense = json.load(open(f"{RUN}/dense_fields.json"))
LH = np.loadtxt(f"{RUN}/loss_history.csv", delimiter=",")
W = np.array([1,1,10,10,10,10,20,200])

# ---------------- fig3 ----------------
fig, ax = plt.subplots(1, 2, figsize=(10.4, 4.0))
steps = LH[:,0]; comps = LH[:,1:]
total = comps @ W
ax[0].semilogy(steps, total, 'k-', lw=2.2)
ax[0].axvline(20000, color='gray', ls='--', lw=1.5)
ax[0].set_xlabel("Iteration"); ax[0].set_ylabel("Weighted total loss (–)")
ax[0].set_title("(a) Total loss", loc="left")
names = [("Energy balance", 0, '#D55E00'), ("Thévenin RC", 1, '#DE8F05'),
         ("$T$ data", 6, '#0173B2'), ("$V_{term}$ data", 7, '#029E73'),
         ("Invariance $R_0$", 2, '#CC78BC')]
for lab, i, col in names:
    ax[1].semilogy(steps, comps[:, i], color=col, lw=1.8, label=lab)
ax[1].axvline(20000, color='gray', ls='--', lw=1.5)
ax[1].set_xlabel("Iteration"); ax[1].set_ylabel("Loss component (–)")
ax[1].set_title("(b) Individual residuals", loc="left")
ax[1].legend(ncol=2, frameon=False, fontsize=10)
fig.tight_layout(); fig.savefig(f"{OUT}/fig3_convergence.png"); plt.close(fig)

# dense predictions & campaign for fig4
import importlib
# rebuild shim model? use dense_fields + parity via stored predictions:
par = pd.read_csv(f"{RUN}/parity.csv") if os.path.exists(f"{RUN}/parity.csv") else None

# ---------------- fig4 ----------------
fig = plt.figure(figsize=(12.6, 4.2))
gs = fig.add_gridspec(1, 3)
a = fig.add_subplot(gs[0, 0])
for c in (3., 5., 7., 9.):
    g, T, _ = truth_traj(c, 200., 0.006)
    a.plot(g/60, T, color=RATE_C[c], lw=3.0, alpha=0.35)
    dd = dense[str(c)]
    a.plot(np.array(dd['t'])/60, dd['T'], '--', color=RATE_C[c], lw=2.0,
           label=f"{int(c)}C")
a.set_xlabel("Time (min)"); a.set_ylabel("Temperature (°C)")
a.set_title("(a) Reconstruction (solid: truth)", loc="left")
a.legend(ncol=2, frameon=False, fontsize=10)
ins = a.inset_axes([0.52, 0.13, 0.44, 0.30])
for c in (3., 5., 7., 9.):
    g, T, _ = truth_traj(c, 200., 0.006)
    dd = dense[str(c)]
    ins.plot(np.array(dd['t'])/60, np.array(dd['T'])-np.interp(dd['t'], g, T),
             color=RATE_C[c], lw=1.0)
ins.axhline(0, color='k', lw=0.5)
ins.set_ylim(-0.5, 0.5); ins.tick_params(labelsize=7)
ins.set_title("residual (K)", fontsize=8); ins.grid(alpha=0.2)
if par is not None:
    b = fig.add_subplot(gs[0, 1])
    b.plot([par.T_meas.min(), par.T_meas.max()],
           [par.T_meas.min(), par.T_meas.max()], color='gray', lw=1.5)
    b.plot(par.T_meas, par.T_pred, '.', color='#0173B2', ms=4, alpha=0.4)
    b.set_xlabel("Measured $T$ (°C)"); b.set_ylabel("Predicted $T$ (°C)")
    b.set_title("(b) Held-out parity, $T$", loc="left")
    b.text(0.05, 0.92, f"RMSE = {summ['rmse_T_noisy']:.2f} K",
           transform=b.transAxes)
    c2 = fig.add_subplot(gs[0, 2])
    c2.plot([par.V_meas.min(), par.V_meas.max()],
            [par.V_meas.min(), par.V_meas.max()], color='gray', lw=1.5)
    c2.plot(par.V_meas, par.V_pred, '.', color='#029E73', ms=4, alpha=0.4)
    c2.set_xlabel("Measured $V_{term}$ (V)")
    c2.set_ylabel("Predicted $V_{term}$ (V)")
    c2.set_title("(c) Held-out parity, $V_{term}$", loc="left")
    c2.text(0.05, 0.92, f"RMSE = {summ['rmse_V_noisy_mV']:.1f} mV",
            transform=c2.transAxes)
fig.tight_layout(); fig.savefig(f"{OUT}/fig4_forward.png"); plt.close(fig)

# ---------------- fig5 ----------------
MK = {3.0: 'o', 5.0: '^', 7.0: 's', 9.0: 'D'}
fig, ax = plt.subplots(2, 2, figsize=(10.4, 8.2))
panels = [("R0", "(a) Ohmic resistance", "$R_0$ ($\\Omega$)", ax[0,0]),
          ("R1", "(b) Polarisation resistance", "$R_1$ ($\\Omega$)", ax[0,1]),
          ("C1", "(c) Polarisation capacitance", "$C_1$ (F)", ax[1,0]),
          ("h", "(d) Heat-transfer coefficient",
           "$h$ (W m$^{-2}$ K$^{-1}$)", ax[1,1])]
for key, title, lab, a in panels:
    t = ident[f"{key}_true"]; p = ident[f"{key}_readout"]
    lo, hi = min(t.min(), p.min()), max(t.max(), p.max())
    pad = 0.05*(hi-lo); lo, hi = lo-pad, hi+pad
    a.plot([lo, hi], [lo, hi], color='gray', lw=1.5)
    for c in (3., 5., 7., 9.):
        m = ident.C_rate == c
        a.plot(t[m], p[m], MK[c], color=RATE_C[c], ms=6, ls='none',
               label=f"{int(c)}C" if key == "R0" else None)
    a.set_xlabel(f"True {lab}"); a.set_ylabel(f"Identified {lab}")
    a.set_title(title, loc="left")
    a.text(0.05, 0.9, f"MAPE = {summ['mape_'+key+'_readout']:.1f}%",
           transform=a.transAxes)
ax[0,0].legend(frameon=False, fontsize=10, loc="lower right")
fig.tight_layout(); fig.savefig(f"{OUT}/fig5_inverse.png"); plt.close(fig)

# ---------------- fig6 ----------------
fig, ax = plt.subplots(1, 3, figsize=(12.6, 4.0))
maps = [("R0", "$R_0$ ($\\Omega$)", true_r0), ("R1", "$R_1$ ($\\Omega$)", true_r1),
        ("C1", "$C_1$ (F)", true_c1)]
for i, (key, lab, tf) in enumerate(maps):
    a = ax[i]
    cs = np.array([3.,5.,7.,9.])
    a.plot(cs, [tf(c) for c in cs], color='gray', lw=3, alpha=0.7,
           label="Ground truth")
    mean = [ident[ident.C_rate==c][f"{key}_readout"].mean() for c in cs]
    lo = [ident[ident.C_rate==c][f"{key}_readout"].min() for c in cs]
    hi = [ident[ident.C_rate==c][f"{key}_readout"].max() for c in cs]
    a.errorbar(cs, mean, yerr=[np.array(mean)-lo, np.array(hi)-mean],
               fmt='o', color='#0173B2', ms=8, capsize=4, lw=1.8,
               label="Identified (range)")
    a.set_xticks([3,5,7,9]); a.set_xlabel("Discharge rate (C)")
    a.set_ylabel(lab)
    a.set_title(f"({chr(97+i)}) {key[0]}$_{key[1]}$ map", loc="left")
ax[0].legend(frameon=False, fontsize=10)
fig.tight_layout(); fig.savefig(f"{OUT}/fig6_parammaps.png"); plt.close(fig)

# ---------------- fig7 ----------------
fig, ax = plt.subplots(1, 2, figsize=(10.8, 4.1))
a = ax[0]
for c in (3., 5., 7., 9.):
    g, _, V1 = truth_traj(c, 200., 0.006)
    m = g <= 300
    a.plot(g[m], V1[m]*1e3, color=RATE_C[c], lw=3.0, alpha=0.35)
    dd = dense[str(c)]
    t = np.array(dd['t']); m2 = t <= 300
    a.plot(t[m2], np.array(dd['V1'])[m2]*1e3, '--', color=RATE_C[c], lw=2.0,
           label=f"{int(c)}C")
a.set_xlabel("Time (s)"); a.set_ylabel("Polarisation voltage $V_1$ (mV)")
a.set_title("(a) Thévenin transient (solid: truth)", loc="left")
a.legend(ncol=2, frameon=False, fontsize=10, loc="lower right")
b = ax[1]
width = 0.2
for j, c in enumerate((3., 5., 7., 9.)):
    vals = [ident[ident.C_rate==c][f"{k}_readout_err"].abs().mean()
            for k in ("R0","R1","C1","h")]
    b.bar(np.arange(4)+ (j-1.5)*width, vals, width, color=RATE_C[c],
          label=f"{int(c)}C")
b.set_xticks(range(4)); b.set_xticklabels(["$R_0$","$R_1$","$C_1$","$h$"])
b.set_ylabel("MAPE (%)")
b.set_title("(b) Identification error by C-rate", loc="left")
b.legend(ncol=2, frameon=False, fontsize=10)
fig.tight_layout(); fig.savefig(f"{OUT}/fig7_transient.png"); plt.close(fig)

# ---------------- fig8 ----------------
fig, ax = plt.subplots(1, 2, figsize=(11.2, 4.2))
a = ax[0]
res = np.linspace(95, 430, 200)
for d in (4., 6., 8.):
    a.plot(res, [true_h(r, d*1e-3) for r in res], color=D_C[d], lw=3,
           alpha=0.5)
    m = ident.thickness == d
    for c in (3., 5., 7., 9.):
        mm = m & (ident.C_rate == c)
        a.plot(ident[mm].Reynolds, ident[mm].h_readout, MK[c], color=D_C[d],
               ms=5, ls='none')
    a.annotate(f"{int(d)} mm", (410, true_h(400, d*1e-3)), color=D_C[d],
               fontsize=11, va="center")
a.set_xlabel("Reynolds number (–)")
a.set_ylabel("$h_{eff}$ (W m$^{-2}$ K$^{-1}$)")
a.set_title("(a) Recovered $h$ map (lines: truth)", loc="left")
b = ax[1]
grid = np.zeros((3,3))
for i, d in enumerate((4.,6.,8.)):
    for j, r in enumerate((100.,200.,400.)):
        m = (ident.thickness==d)&(ident.Reynolds==r)
        grid[i,j] = ident[m].h_readout_err.abs().mean()
im = b.imshow(grid, cmap="Blues", aspect="auto")
for i in range(3):
    for j in range(3):
        col = 'white' if grid[i,j] > grid.max()*0.6 else 'black'
        b.text(j, i, f"{grid[i,j]:.1f}", ha="center", va="center", color=col)
b.set_xticks(range(3)); b.set_xticklabels([100,200,400])
b.set_yticks(range(3)); b.set_yticklabels([4,6,8])
b.set_xlabel("Reynolds number (–)"); b.set_ylabel("$d_{PCM}$ (mm)")
b.set_title("(b) Relative error of $h$ (%, mean over C-rates)", loc="left")
cb = fig.colorbar(im, ax=b); cb.set_label("relative error (%)")
b.grid(False)
fig.tight_layout(); fig.savefig(f"{OUT}/fig8_hmap.png"); plt.close(fig)
print("all figures written to", OUT)
