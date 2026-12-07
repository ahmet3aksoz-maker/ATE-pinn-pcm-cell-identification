"""Render the three-dimensional identifiability panels.

Reads only the frozen CSV files, so this renderer and the MATLAB twin cannot
disagree. Three panels, each a surface over two design variables.

  (a) the Cramer-Rao standard deviation of h over discharge rate and Reynolds
      number, which falls as either rises
  (b) the condition number of the Fisher matrix over the same plane, which
      rises with discharge rate while the bound on h is falling

The two move in opposite senses, which is the point. A higher rate buys
absolute information on the thermal parameter and at the same time widens the
gap between the best and worst determined directions, which is the effect the
read-out stage exists to handle.

The heat-transfer law itself is also rendered, as a check that the frozen
surface matches the law in the text, but it is not placed in the paper
because the existing recovered-coefficient figure already shows it. Panel
widths are set so that no scaling happens at 0.48 of a 390 pt text width,
which keeps the axis text at its intended size.

Usage: python make_fig_ident3d.py
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

import fig3d as F
import paths as P

DATA = P.FIGDATA
FIGS = P.FIGS


def grid(df, xcol, ycol, zcol):
    p = df.pivot_table(index=xcol, columns=ycol, values=zcol)
    X, Y = np.meshgrid(p.index.to_numpy(), p.columns.to_numpy(), indexing="ij")
    return X, Y, p.to_numpy()


def panel_a():
    df = pd.read_csv(os.path.join(DATA, "hmap_surface.csv"))
    X, Y, Z = grid(df, "Reynolds", "thickness", "h")
    # the two gradients oppose along the default azimuth, which flattens the
    # sheet to a ribbon, so this panel is turned to show both
    fig, ax = F.surface3d(
        X, Y, Z, view=(26, -118), size=(2.60, 2.05),
        labels=("$Re$", "$d_{\\mathrm{PCM}}$ / mm",
                "$h$ / W m$^{-2}$ K$^{-1}$"))
    pts = pd.read_csv(os.path.join(DATA, "hmap_points.csv"))
    ax.scatter(pts.Reynolds, pts.thickness, pts.h, s=11, c=F.VERM,
               depthshade=False, edgecolors="none", zorder=12)
    F.note(ax, 0.00, 0.95, "9 campaign grid points", F.VERM)
    F.save(fig, os.path.join(FIGS, "f11x_hlaw_check"))
    return float(Z.min()), float(Z.max())


def panel_b():
    df = pd.read_csv(os.path.join(DATA, "fisher_surface.csv"))
    X, Y, Z = grid(df, "C_rate", "Reynolds", "crlb_h")
    fig, ax = F.surface3d(
        X, Y, Z, view=(24, -62), size=(2.60, 2.05),
        labels=("discharge rate / C", "$Re$", "$\\sigma_h$ / \\%"))
    F.note(ax, 0.00, 0.93, "bound falls with rate and with $Re$", F.INK)
    F.save(fig, os.path.join(FIGS, "f11a_crlbh"))
    return float(Z.min()), float(Z.max())


def panel_c():
    df = pd.read_csv(os.path.join(DATA, "fisher_surface.csv"))
    X, Y, Z = grid(df, "C_rate", "Reynolds", "cond_fim")
    fig, ax = F.surface3d(
        X, Y, Z, view=(24, -62), size=(2.60, 2.05),
        labels=("discharge rate / C", "$Re$", "$\\kappa(F)$"))
    F.note(ax, 0.00, 0.93, "disparity grows with rate", F.INK)
    F.save(fig, os.path.join(FIGS, "f11b_cond"))
    return float(Z.min()), float(Z.max())


def main():
    F.setup(base=7)
    os.makedirs(FIGS, exist_ok=True)
    a = panel_a()
    b = panel_b()
    c = panel_c()
    print(f"  h law        {a[0]:.1f} to {a[1]:.1f} W m-2 K-1")
    print(f"  bound on h   {b[0]:.2f} to {b[1]:.2f} percent")
    print(f"  condition    {c[0]:.0f} to {c[1]:.0f}")
    print("written to", FIGS)


if __name__ == "__main__":
    main()
