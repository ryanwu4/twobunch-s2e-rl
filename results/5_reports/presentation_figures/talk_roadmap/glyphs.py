"""Small data panels inside the roadmap boxes, drawn from out/roadmap_data.npz.

Longitudinal phase space is drawn against time (-z, um) and relative energy (%), so it reads the same way round as the
DTOTR2 screen image (streak along x, energy up).
"""
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from scipy.ndimage import gaussian_filter, label

import style

MASS = 0.985      # the region outline encloses this share of the pushed-forward ball points (smoothed occupancy)


def _frame(d, step):
    bmad = np.r_[d[f"s{step}_drive_bmad"], d[f"s{step}_witness_bmad"]]
    return bmad[:, 0].mean(), bmad[:, 1].mean()


def _lps(a, z0, p0):
    return -(a[:, 0] - z0) * 1e6, (a[:, 1] / p0 - 1) * 100


def _extent(d, step, pad=0.08):
    z0, p0 = _frame(d, step)
    x, y = _lps(np.r_[d[f"s{step}_drive_region"], d[f"s{step}_witness_region"]], z0, p0)
    ext = [np.percentile(x, [0.05, 99.95]), np.percentile(y, [0.05, 99.95])]
    return [[a - pad * (b - a), b + pad * (b - a)] for a, b in ext]


def _occupied(x, y, ext, bins=220):
    """Cells holding MASS of the smoothed point density, with detached sampling-noise islands dropped."""
    hist, xe, ye = np.histogram2d(x, y, bins=bins, range=ext)
    s = gaussian_filter(hist, 2.4)
    v = np.sort(s.ravel())[::-1]
    level = v[np.searchsorted(np.cumsum(v) / v.sum(), MASS)]
    lab, _ = label(s >= level)
    size = np.bincount(lab.ravel())[1:]
    return np.isin(lab, 1 + np.where(size >= 0.05 * size.max())[0]), xe, ye


def region(ax, d, step, n_bmad=5000, dot=0.7):
    """Calibrated region as one outline (union of drive and witness), Bmad particles in white."""
    z0, p0 = _frame(d, step)
    ext = _extent(d, step)
    union = None
    for bunch in ("drive", "witness"):
        m, xe, ye = _occupied(*_lps(d[f"s{step}_{bunch}_region"], z0, p0), ext)
        union = m if union is None else union | m
    s = gaussian_filter(union.astype(float), 1.2)
    xc, yc = (xe[1:] + xe[:-1]) / 2, (ye[1:] + ye[:-1]) / 2
    ax.contourf(xc, yc, s.T, levels=[0.5, 2], colors=[style.MODEL], alpha=0.2)
    ax.contour(xc, yc, s.T, levels=[0.5], colors=[style.MODEL], linewidths=1.8)
    bmad = np.r_[d[f"s{step}_drive_bmad"], d[f"s{step}_witness_bmad"]]
    bmad = bmad[np.random.default_rng(0).choice(len(bmad), min(n_bmad, len(bmad)), replace=False)]
    ax.scatter(*_lps(bmad, z0, p0), s=dot, c=style.INK, lw=0, alpha=0.8, zorder=3)
    ax.set_xlim(*ext[0])
    ax.set_ylim(*ext[1])


def surrogate(ax, d, step):
    """Gaussian base -> coupling layers -> the flow's samples at this step's inputs."""
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    z = np.random.default_rng(5).normal(0, 0.42, (600, 2))
    ax.scatter(1.3 + z[:, 0], 2 + z[:, 1], s=2.5, c=style.MUTED, lw=0, alpha=0.6)
    for i, x in enumerate(np.linspace(3.2, 5.6, 4)):
        ax.add_patch(FancyBboxPatch((x - 0.18, 0.7), 0.36, 2.6, boxstyle="round,pad=0,rounding_size=0.12",
                                    fc="#3d3d3d" if i % 2 == 0 else "#2c2c2c", ec="#777777", lw=0.8))
    for x0, x1 in ((2.5, 2.95), (5.85, 6.4)):
        ax.add_patch(FancyArrowPatch((x0, 2), (x1, 2), arrowstyle="-|>", mutation_scale=10, lw=1.3, color=style.ARROW))
    sub = ax.inset_axes([0.66, 0.03, 0.34, 0.94])
    sub.set_xticks([])
    sub.set_yticks([])
    for sp in sub.spines.values():
        sp.set_visible(False)
    z0, p0 = _frame(d, step)
    for bunch in ("drive", "witness"):
        sub.scatter(*_lps(d[f"s{step}_{bunch}_flow"], z0, p0), s=1.3, c=style.MODEL, lw=0, alpha=0.6)
    ext = _extent(d, step)
    sub.set_xlim(*ext[0])
    sub.set_ylim(*ext[1])


def trajectory(ax, d, label_size=15):
    """Closed-loop trajectory: the detuned start, then the controlled steps with the model spacing, its per-step
    conformal band, the Bmad spacing and the goal."""
    pre_b, pre_m = d["traj_pre_bmad_um"], d["traj_pre_model_um"]
    bmad, model, q, goal = d["traj_bmad_um"], d["traj_model_um"], d["traj_q_um"], float(d["traj_goal_um"])
    s_pre = np.arange(1 - len(pre_b), 1)
    s = np.arange(1, len(bmad) + 1)
    ax.fill_between(s, model - q, model + q, color=style.MODEL, alpha=0.3, lw=0)
    ax.plot(np.r_[s_pre, s], np.r_[pre_m, model], color=style.MODEL, lw=1.6)
    ax.axhline(goal, color="#777777", lw=1.1, ls=(0, (3, 2)))
    ax.axvline(0.5, color=style.RL, lw=1.3, ls=(0, (3, 2)))
    ax.scatter(np.r_[s_pre, s], np.r_[pre_b, bmad], s=9, c=style.INK, lw=0, zorder=3)
    lo = min(pre_b.min(), bmad.min(), (model - q).min())
    hi = max(pre_b.max(), bmad.max(), (model + q).max())
    ax.set_xlim(s_pre[0] - 0.7, len(s) + 0.7)
    ax.set_ylim(lo - 0.08 * (hi - lo), hi + 0.3 * (hi - lo))
    ax.text(1.0, hi + 0.17 * (hi - lo), "RL on", color=style.RL, fontsize=label_size, ha="left", va="center")
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color(style.INK)


def measured(ax, d, step):
    im = d[f"s{step}_image"]
    ax.imshow(im, cmap="magma", origin="lower", aspect="auto", vmin=0, vmax=np.percentile(im, 99.8),
              interpolation="antialiased")       # origin lower: higher row = higher energy, as in the fit figures
    rows = np.where(im.sum(1) > 0.02 * im.sum(1).max())[0]
    cols = np.where(im.sum(0) > 0.02 * im.sum(0).max())[0]
    ax.set_xlim(cols.min() - 12, cols.max() + 12)
    ax.set_ylim(rows.min() - 10, rows.max() + 10)


def policy(bg, cx, cy, s, color):
    """Schematic policy network: observations -> hidden layer -> the two knob moves."""
    layers = [[(cx + x * s, cy + y * s) for y in np.linspace(-0.8, 0.8, n)] for x, n in ((-1, 4), (0, 5), (1, 2))]
    for a, b in zip(layers[:-1], layers[1:]):
        for p in a:
            for q in b:
                bg.plot([p[0], q[0]], [p[1], q[1]], color="#555555", lw=0.8, zorder=2)
    for i, layer in enumerate(layers):
        for p in layer:
            bg.add_patch(Circle(p, 0.155 * s, fc=color if i == 2 else "#1a1a1a", ec=color, lw=1.4, zorder=3))
