"""Freeze the numbers behind the three-dimensional identifiability figure.

Nothing is plotted that does not pass through these files, so the Python
renderer and the MATLAB twin read the same values and a reader can rerun
either. Two quantities are written.

The first is the ground-truth heat-transfer law of the identification model,
evaluated on a dense grid over cooling Reynolds number and jacket thickness.
It is an analytic expression, so it can be evaluated anywhere in the envelope.

The second is the conditioning of the Fisher matrix in log-parameter
coordinates, evaluated on a dense grid over discharge rate and Reynolds
number at the middle jacket thickness, and separately at the 36 campaign
design points. Conditioning is a property of the model and the sampling plan
rather than of any particular record, so it too is defined everywhere.

Writes figdata/hmap_surface.csv, figdata/hmap_points.csv,
figdata/fisher_surface.csv and figdata/fisher_points.csv.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

import paths as P
import revlib as R

OUT = P.FIGDATA

RE_LEVELS = (100.0, 200.0, 400.0)
THICK_LEVELS = (4.0, 6.0, 8.0)
RATE_LEVELS = (3.0, 5.0, 7.0, 9.0)
N_GRID = 41


def h_law(re, d_mm):
    """Equation for the effective coefficient, referred to the outer area."""
    return R.true_h(re, d_mm * 1e-3)


def t_grid_for(c_rate, n_per=120):
    """The sampling plan the campaign uses at a design point, without noise."""
    t_end = 3600.0 / c_rate * 0.9
    u = np.linspace(0.0, 1.0, n_per) ** 1.4
    return np.sort(u * t_end)


def point_stats(c_rate, re, d_mm):
    """Conditioning and the Cramer-Rao standard deviation of h, together.

    They answer different questions and the figure needs both. The condition
    number measures how far apart the best and worst determined directions
    are. The bound on h measures how well h itself is determined.
    """
    _, fim = R.fisher_point(c_rate, re, d_mm, t_grid_for(c_rate))
    s = R.crlb_from_fim(fim)
    return s["cond"], float(s["crlb_pct"][3])


def main():
    os.makedirs(OUT, exist_ok=True)

    # 1. the heat-transfer law over its two arguments
    re = np.linspace(RE_LEVELS[0], RE_LEVELS[-1], N_GRID)
    dd = np.linspace(THICK_LEVELS[0], THICK_LEVELS[-1], N_GRID)
    RE, DD = np.meshgrid(re, dd, indexing="ij")
    H = h_law(RE, DD)
    pd.DataFrame(dict(Reynolds=RE.ravel(), thickness=DD.ravel(),
                      h=H.ravel())).to_csv(
        os.path.join(OUT, "hmap_surface.csv"), index=False)

    rows = [dict(Reynolds=r, thickness=d, h=h_law(r, d))
            for r in RE_LEVELS for d in THICK_LEVELS]
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "hmap_points.csv"), index=False)

    # 2. conditioning of the Fisher matrix over rate and Reynolds number
    rate = np.linspace(RATE_LEVELS[0], RATE_LEVELS[-1], N_GRID)
    re2 = np.linspace(RE_LEVELS[0], RE_LEVELS[-1], N_GRID)
    CR, RE2 = np.meshgrid(rate, re2, indexing="ij")
    K = np.empty_like(CR)
    S = np.empty_like(CR)
    for i in range(CR.shape[0]):
        for j in range(CR.shape[1]):
            K[i, j], S[i, j] = point_stats(CR[i, j], RE2[i, j], THICK_LEVELS[1])
    pd.DataFrame(dict(C_rate=CR.ravel(), Reynolds=RE2.ravel(),
                      cond_fim=K.ravel(), crlb_h=S.ravel())).to_csv(
        os.path.join(OUT, "fisher_surface.csv"), index=False)

    rows = []
    for c in RATE_LEVELS:
        for r in RE_LEVELS:
            for d in THICK_LEVELS:
                k, s = point_stats(c, r, d)
                rows.append(dict(C_rate=c, Reynolds=r, thickness=d,
                                 cond_fim=k, crlb_h=s))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "fisher_points.csv"),
                              index=False)

    print("written to", OUT)


if __name__ == "__main__":
    main()
