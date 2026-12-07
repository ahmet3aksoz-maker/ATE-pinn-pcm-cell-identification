"""Helpers for the three-dimensional surface figures.

Call setup() once, then use surface3d, note and save.
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LightSource
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

# colour-blind safe palette
BLUE, VERM, GREEN, PURP, ORNG, TEAL = ('#1F6FE0', '#E8452B', '#149457',
                                       '#8E44AD', '#DE7A00', '#0E9EB0')
INK = '#222222'
PARULA = LinearSegmentedColormap.from_list('parula', [
    (0.2081, 0.1663, 0.5292), (0.0590, 0.3598, 0.8683), (0.0780, 0.5040, 0.8384),
    (0.0244, 0.6162, 0.7681), (0.1157, 0.6898, 0.6627), (0.3485, 0.7520, 0.4471),
    (0.6720, 0.7537, 0.2785), (0.9378, 0.7298, 0.2109), (0.9763, 0.9831, 0.0538)])
META = {'Creator': None, 'Producer': None, 'CreationDate': None}


def setup(base=7):
    """Serif fonts, inward ticks, light grid."""
    plt.rcParams.update({'font.family': 'serif',
                         'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'],
                         'mathtext.fontset': 'stix'})
    plt.rcParams.update({'font.size': base, 'axes.labelsize': base + 0.5,
                         'xtick.labelsize': base - 0.5, 'ytick.labelsize': base - 0.5,
                         'legend.fontsize': base - 0.7, 'axes.linewidth': 0.6,
                         'lines.linewidth': 1.2, 'pdf.fonttype': 42, 'axes.grid': True,
                         'grid.alpha': 0.25, 'xtick.direction': 'in', 'ytick.direction': 'in'})


def pane3d(ax, labelsize=6.5):
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.set_facecolor((0.97, 0.97, 0.96, 1.0))
        a.pane.set_edgecolor('#bbbbbb')
        a._axinfo['grid'].update(color='#d0d0d0', linewidth=0.4)
    ax.tick_params(pad=0.5, labelsize=labelsize)


def surface3d(X, Y, Z, labels=('x', 'y', 'z'), zlim=None, view=(27, -58),
              size=(3.4, 2.05), floor_mask=None, floor_color=GREEN, cuts=(),
              alpha=0.95, vert_exag=None, box=(1.35, 1, 0.65)):
    """Shaded parula surface. floor_mask (bool array like Z) paints the
    feasible region on the floor; cuts is a list of (row_index, colour) drawn
    as lines along the first axis. NaN in Z leaves holes (use for blow-ups)."""
    fig = plt.figure(figsize=size)
    ax = fig.add_subplot(projection='3d')
    Zs = np.array(Z, dtype=float)
    top = np.nanmax(Zs) if zlim is None else zlim[1]
    fill = np.nan_to_num(Zs, nan=top)
    span = (np.nanmax(fill) - np.nanmin(fill)) or 1.0
    ve = vert_exag if vert_exag is not None else 6.0 / span
    rgb = LightSource(azdeg=315, altdeg=40).shade(fill, cmap=PARULA, vert_exag=ve, blend_mode='soft')
    ax.plot_surface(X, Y, Zs, facecolors=rgb, rstride=1, cstride=1, lw=0,
                    antialiased=True, shade=False, alpha=alpha)
    z0 = 0 if zlim is None else zlim[0]
    if floor_mask is not None:
        ax.contourf(X, Y, np.asarray(floor_mask, float), levels=[0.5, 1.5], zdir='z',
                    offset=z0, colors=[floor_color], alpha=0.55)
    for row, col in cuts:
        ax.plot(X[row], Y[row], Zs[row], color=col, lw=1.5, zorder=10)
    ax.set_xlabel(labels[0], labelpad=-4)
    ax.set_ylabel(labels[1], labelpad=-4)
    ax.set_zlabel(labels[2], labelpad=-5)
    if zlim is not None:
        ax.set_zlim(*zlim)
    ax.view_init(elev=view[0], azim=view[1])
    ax.set_box_aspect(box)
    pane3d(ax)
    fig.subplots_adjust(0, 0.02, 1, 1)
    return fig, ax


def note(ax, x, y, text, color=INK, size=6.3):
    """Label in axes coordinates; text2D for 3D axes so it ignores the view."""
    f = ax.text2D if hasattr(ax, 'text2D') else ax.text
    return f(x, y, text, transform=ax.transAxes, fontsize=size, color=color)


def callout(ax, xy, xytext, text, color=INK, size=6.5):
    """Boxed label with an arrow from the label to a feature, data coordinates
    (pixel coordinates on an image)."""
    ax.annotate(text, xy=xy, xytext=xytext, textcoords='data', fontsize=size, color=color,
                ha='center', va='center',
                bbox=dict(boxstyle='round,pad=0.25', fc='white', ec=color, lw=0.6, alpha=0.92),
                arrowprops=dict(arrowstyle='-|>', color=color, lw=0.8, mutation_scale=7))


def photo_panel(paths, height=1.25, callouts=None, stack=False):
    """One or more real photographs side by side (or stacked when they are
    halves of one picture), each with its own list of
    ((x, y), (tx, ty), text, colour) callouts in that image's pixels."""
    from PIL import Image
    ims = [np.asarray(Image.open(p).convert('RGB')) for p in paths]
    callouts = callouts or [[] for _ in ims]
    if stack:
        w = min(i.shape[1] for i in ims)
        im = np.vstack([i[:, :w] for i in ims])
        fig, ax = plt.subplots(figsize=(height * im.shape[1] / im.shape[0], height))
        ax.imshow(im); ax.set_axis_off()
        for c in sum(callouts, []):
            callout(ax, *c)
        fig.subplots_adjust(0, 0, 1, 1)
        return fig
    ratios = [i.shape[1] / i.shape[0] for i in ims]
    fig, axs = plt.subplots(1, len(ims), figsize=(height * sum(ratios) * 1.02, height),
                            gridspec_kw={'wspace': 0.04, 'width_ratios': ratios})
    axs = np.atleast_1d(axs)
    for ax, im, cs in zip(axs, ims, callouts):
        ax.imshow(im); ax.set_axis_off()
        for c in cs:
            callout(ax, *c)
    fig.subplots_adjust(0, 0, 1, 1)
    return fig


def save(fig, stem, dpi_png=200):
    """Tight vector PDF plus PNG preview, empty creator metadata."""
    d = os.path.dirname(stem)
    if d:
        os.makedirs(d, exist_ok=True)
    fig.savefig(stem + '.pdf', metadata=META, bbox_inches='tight', pad_inches=0.015)
    fig.savefig(stem + '.png', dpi=dpi_png, bbox_inches='tight', pad_inches=0.015)
    plt.close(fig)
