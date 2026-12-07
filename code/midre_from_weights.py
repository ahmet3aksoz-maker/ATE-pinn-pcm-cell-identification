"""Mid-Reynolds read-out of h from saved network weights.

The physics-projected read-out is evaluated at Re = 150 and 300, between the
trained Reynolds levels, for every run that carries weights.pt. Where
runs/<run>/midre_readout.csv is present the recomputed values are compared
with it, and where it is missing the file is written.

Usage: python midre_from_weights.py [run ...]
"""
import os
import sys

os.environ.setdefault("DDE_BACKEND", "pytorch")
import numpy as np
import pandas as pd
import torch

import battwin_fast as F
import paths as P
from battwin_ext import DESIGN_C_RATES, readout_point, true_h

# architecture of each run that saved its weights
ARCH = dict(s42="shared", s1="shared", s2="shared", s3="shared", s7="shared",
            s42full="shared", ocv_nl="shared", rc2="shared", t2n="shared",
            bias05="shared", w100="shared", invhard="invhard")


def load_model(run):
    core, net_fn, _ = F.build_fast(P.data("camp.csv"), arch=ARCH[run])
    core.load_state_dict(torch.load(P.run(run, "weights.pt"),
                                    map_location="cpu", weights_only=True))

    class Model:
        def predict(self, x):
            with torch.no_grad():
                xt = torch.as_tensor(np.asarray(x, float), dtype=torch.float64)
                return net_fn(xt).numpy()
    return Model()


def midre_table(model):
    rows = []
    for c in DESIGN_C_RATES:
        for re in (150.0, 300.0):
            for d in (4.0, 6.0, 8.0):
                th = true_h(re, d * 1e-3)
                ro = readout_point(model, c, re, d)
                rows.append(dict(C_rate=c, Reynolds=re, thickness=d,
                                 h_true=th, h_readout=ro["h"],
                                 h_err=100 * (ro["h"] - th) / th))
    return pd.DataFrame(rows)


def main():
    for run in sys.argv[1:] or list(ARCH):
        new = midre_table(load_model(run))
        err = new.h_err.abs()
        line = (f"{run:8s} mid-Re h MAPE {err.mean():6.2f} %  "
                f"worst {err.max():6.1f} %")
        out = P.run(run, "midre_readout.csv")
        if os.path.exists(out):
            old = pd.read_csv(out)
            diff = float(np.max(np.abs(new.h_err.to_numpy()
                                       - old.h_err.to_numpy())))
            print(f"{line}  | stored file differs by at most {diff:.1e} "
                  "percentage points")
        else:
            new.to_csv(out, index=False)
            print(f"{line}  | written {out}")


if __name__ == "__main__":
    main()
