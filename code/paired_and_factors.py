"""Paired comparison and the three-factor variance decomposition.

Two additions to Sections 4.7 and 4.8.

First, Table 15 reports means with intervals over ten campaigns, which does not
by itself establish that the joint estimator wins on every campaign rather than
on average. The campaigns are shared between routes, so the comparison is
paired and the paired statistic is the right one. Reported here as the number
of campaigns won, the paired mean difference with its interval, and an exact
sign test.

Second, there are three sources of variability, the training seed, the
noise realisation and the sampling-time selection. The learned route can only
separate initialisation from data within the budget available. The classical
routes are cheap, so the full three-factor decomposition is done here and
reported alongside.

Writes results/paired.json and results/factors.json.
"""

from __future__ import annotations

import json
import os
import sys
from itertools import product
from math import comb

import numpy as np
import pandas as pd

import paths as P  # noqa: E402

import revlib as R  # noqa: E402
from revlib import PARAM_NAMES  # noqa: E402

def _t(n):
    """Two-sided 95 percent Student t quantile on n-1 degrees of freedom.

    Five replicates and ten campaigns are small samples, so the normal
    quantile understates the interval and the t quantile is the correct
    one. It is 2.776 at five and 2.262 at ten.
    """
    from scipy import stats
    return float(stats.t.ppf(0.975, n - 1))


RES = P.RESULTS
DENSITIES = (8, 15, 30, 60, 120)


def sign_test_p(wins, n):
    """Two-sided exact sign test, no ties."""
    k = min(wins, n - wins)
    tail = sum(comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired():
    cs = pd.read_csv(os.path.join(RES, "classical_study.csv"))
    out = {}
    print("paired comparison, joint against per-point, over ten campaigns")
    for n_per in DENSITIES:
        a = cs[(cs.route == "joint") & (cs.n_per == n_per)].sort_values("draw")
        b = cs[(cs.route == "nls") & (cs.n_per == n_per)].sort_values("draw")
        rec = {}
        for k in PARAM_NAMES:
            d = b[f"mape_{k}"].to_numpy() - a[f"mape_{k}"].to_numpy()
            wins = int((d > 0).sum())
            n = len(d)
            mean = float(d.mean())
            half = float(_t(n) * d.std(ddof=1) / np.sqrt(n))
            rec[k] = dict(wins=wins, n=n, mean_diff=mean, ci_half=half,
                          p_sign=sign_test_p(wins, n),
                          ratio=float(b[f"mape_{k}"].mean()
                                      / a[f"mape_{k}"].mean()))
        out[str(n_per)] = rec
        cells = " ".join(f"{k} {rec[k]['wins']}/{rec[k]['n']}"
                         for k in PARAM_NAMES)
        print(f"  n={n_per:4d}  campaigns won  {cells}"
              f"   p={rec['R0']['p_sign']:.4f}")
    with open(os.path.join(RES, "paired.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    return out


def factors(n_per=15, n_levels=4):
    """Vary one factor at a time around a fixed reference design.

    The sampling plan and the noise draw are on independent streams, so each
    can be held while the other moves. Reported as the standard deviation of
    the campaign-level mean absolute error across the levels of each factor.
    """
    ref_s, ref_n = 7001, 8001
    res = {}
    for label, seeds in (
            ("noise only", [(ref_s, ref_n + i) for i in range(n_levels)]),
            ("sampling only", [(ref_s + i, ref_n) for i in range(n_levels)]),
            ("both", [(ref_s + i, ref_n + i) for i in range(n_levels)])):
        rows = {route: {k: [] for k in PARAM_NAMES}
                for route in ("nls", "joint")}
        for s, nz in seeds:
            df = R.generate_campaign(n_per=n_per, sample_seed=s, noise_seed=nz)
            _, agg_n = R.pointwise_nls(df)
            _, agg_j = R.joint_nls(df, order="quad")
            for k in PARAM_NAMES:
                rows["nls"][k].append(agg_n[f"mape_{k}"])
                rows["joint"][k].append(agg_j[f"mape_{k}"])
        res[label] = {route: {k: dict(mean=float(np.mean(v)),
                                      sd=float(np.std(v, ddof=1)))
                              for k, v in d.items()}
                      for route, d in rows.items()}
        print(f"  [{label:14s}] "
              + "  ".join(f"{route} sd "
                          + "/".join(f"{res[label][route][k]['sd']:.2f}"
                                     for k in PARAM_NAMES)
                          for route in ("nls", "joint")), flush=True)
    res["n_per"] = n_per
    res["n_levels"] = n_levels
    with open(os.path.join(RES, "factors.json"), "w") as fh:
        json.dump(res, fh, indent=2)
    return res


if __name__ == "__main__":
    paired()
    print("\nthree-factor decomposition at 15 samples per condition")
    factors()
    print("\nwritten", RES)
