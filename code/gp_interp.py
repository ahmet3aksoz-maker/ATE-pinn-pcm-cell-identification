"""NLS + Gaussian-process interpolation evaluated at unseen Reynolds numbers."""
import json, numpy as np, pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
import battwin_ext as B
import paths as P

nls = pd.DataFrame(json.load(open(P.run('nls_camp', 'nls.json')))['points'])
X = np.column_stack([nls.C_rate, np.log(nls.Reynolds), nls.thickness])
mu, sd = X.mean(0), X.std(0)
Xs = (X - mu) / sd

def fit_gp(y):
    k = ConstantKernel(1.0) * RBF([1.0]*3) + WhiteKernel(1e-6, (1e-9, 1e-2))
    g = GaussianProcessRegressor(kernel=k, normalize_y=True, n_restarts_optimizer=3, random_state=0)
    g.fit(Xs, y)
    return g

gps = {p: fit_gp(nls[p].to_numpy()) for p in ("R0","R1","C1","h")}

rows = []
for c in (3.,5.,7.,9.):
    for re in (150., 300.):
        for d in (4.,6.,8.):
            xq = (np.array([[c, np.log(re), d]]) - mu) / sd
            truth = dict(R0=B.true_r0(c), R1=B.true_r1(c), C1=B.true_c1(c),
                         h=B.true_h(re, d*1e-3))
            row = dict(C_rate=c, Reynolds=re, thickness=d)
            for p in ("R0","R1","C1","h"):
                pred = float(gps[p].predict(xq)[0])
                row[p] = pred
                row[p+"_err"] = 100*(pred-truth[p])/truth[p]
            rows.append(row)
out = pd.DataFrame(rows)
out.to_csv(P.result("gp_interp.csv"), index=False)
agg = {p: round(float(out[p+"_err"].abs().mean()),2) for p in ("R0","R1","C1","h")}
worst = {p: round(float(out[p+"_err"].abs().max()),2) for p in ("R0","R1","C1","h")}
print("NLS+GP at Re in {150,300}: MAPE", agg)
print("worst:", worst)
print("h by Re:", out.groupby("Reynolds")["h_err"].apply(lambda s: round(s.abs().mean(),2)).to_dict())
