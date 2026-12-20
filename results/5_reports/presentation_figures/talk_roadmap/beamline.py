"""FACET-II beamline map for the roadmap, in schematic units (u along 0..10, v across).

Layout checked against the lattice floor coordinates (lattice_check.py, FACET2-S2E f2_elec): injector off the linac
axis, joined by the DL10 dogleg; L1; BC11 and BC14 4-bend chicanes bulging to one side (BC14 0.44 m, BC11 0.25 m);
L2 (342 m) shorter than L3 (506 m); BC20 a W chicane bulging to the other side (outer dips 236 mm at B2LE / B2RE,
centre 116 mm at Q6E) with the S1, S2, S3 sextupoles on the inner slopes; final focus with the XTCAV; the vertical
spectrometer bend B5D36; the screen. Lengths are schematic, not to scale.

Hidden machine errors drawn in the refit colour: offsets of the S1 and S2 sextupoles (on movers; the fitted offsets).
Control knobs drawn in the RL colour: the L1 and L2 phases.
"""
import numpy as np
from matplotlib.patches import Ellipse, Rectangle

import style

PATH = [(0.1, 0.55), (1.25, 0.55), (1.6, 0.0),                    # injector, DL10 dogleg
        (2.45, 0.0), (2.58, 0.25), (2.87, 0.25), (3.0, 0.0),       # BC11
        (4.9, 0.0), (5.05, 0.4), (5.45, 0.4), (5.6, 0.0),          # BC14
        (8.0, 0.0), (8.15, -0.42), (8.45, -0.2), (8.55, -0.2), (8.85, -0.42), (9.0, 0.0),   # BC20 (W)
        (9.68, 0.0), (9.97, -0.12)]                                # FF, XTCAV, B5D36, screen
BENDS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17)
LINACS = {"L0A": (0.38, 0.72, 0.55), "L0B": (0.8, 1.15, 0.55), "L1": (1.75, 2.3, 0.0), "L2": (3.15, 4.75, 0.0),
          "L3": (5.75, 7.85, 0.0)}
L1_HIT = (2.02, -0.17)        # where the RL arrow lands (bottom of L1)
BC20_HIT = (8.5, -0.62)       # where the refit arrow lands (under the W)


def _on(p, q, t):
    return p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])


def draw(ax, x0, y0, sx, sy, errors_lit=True, knobs_lit=True, fs=style.FS["beamline"], lw=2.4):
    """Draw at x0 + u*sx, y0 + v*sy (inches on the background axes). `*_lit` False draws that group in grey."""
    X = lambda u: x0 + np.asarray(u) * sx  # noqa: E731
    Y = lambda v: y0 + np.asarray(v) * sy  # noqa: E731
    sq = sx / sy                          # keeps squares square
    ecol = style.REFIT if errors_lit else None
    kcol = style.RL if knobs_lit else None
    P = np.array(PATH)
    ax.plot(X(P[:, 0]), Y(P[:, 1]), color=style.LINE, lw=lw, zorder=2, solid_joinstyle="round")
    if ecol:
        ax.add_patch(Ellipse((X(8.5), Y(-0.28)), 1.44 * sx, 1.44 * sq * sy, fc=ecol, ec="none", alpha=0.2, zorder=1))
    a = 0.085
    for i in BENDS:
        u, v = PATH[i]
        ax.add_patch(Rectangle((X(u) - a * sx / 2, Y(v) - a * sq * sy / 2), a * sx, a * sq * sy, fc="#777777",
                               ec="none", zorder=3))
    for name, (u0, u1, v) in LINACS.items():
        knob = kcol and name in ("L1", "L2")
        ax.add_patch(Rectangle((X(u0), Y(v - 0.15)), (u1 - u0) * sx, 0.3 * sy, fc=kcol if knob else "#2a2a2a",
                               ec=kcol if knob else "#888888", lw=1.4 if knob else 0.8, zorder=3))
        if name in ("L1", "L2"):
            ax.text(X((u0 + u1) / 2), Y(v + 0.36), name, ha="center", va="center", fontsize=fs,
                    color=kcol or style.MUTED, zorder=3)
    ax.add_patch(Rectangle((X(0.08), Y(0.36)), 0.22 * sx, 0.38 * sy, fc="#888888", ec="none", zorder=3))   # gun
    for u in (9.12, 9.22, 9.55):                                                                           # FF quads
        ax.add_patch(Rectangle((X(u - 0.02), Y(-0.17)), 0.04 * sx, 0.34 * sy, fc="#888888", ec="none", zorder=3))
    ax.add_patch(Rectangle((X(9.3), Y(-0.11)), 0.16 * sx, 0.22 * sy, fc="#2a2a2a", ec="#aaaaaa", lw=0.8, zorder=3))
    ax.plot(X([9.99, 9.99]), Y([-0.42, 0.18]), color=style.INK, lw=lw + 0.8, zorder=3)                    # screen
    left, right = (PATH[12], PATH[13]), (PATH[14], PATH[15])
    sext = [(_on(*left, 0.22), 1), (_on(*left, 0.5), -1), (_on(*left, 0.82), 0),       # S1EL, S2EL, S3EL
            (_on(*right, 0.18), 0), (_on(*right, 0.5), 1), (_on(*right, 0.78), -1)]    # S3ER, S2ER, S1ER
    b = 0.075
    for (u, v), sgn in sext:
        hx, hy = b * sx, b * sq * sy
        if sgn and ecol:
            ax.add_patch(Rectangle((X(u) - hx / 2, Y(v) - hy / 2), hx, hy, fc="none", ec="#777777", lw=0.7,
                                   ls=(0, (2, 1.5)), zorder=3))
            ax.add_patch(Rectangle((X(u) - hx / 2, Y(v + 0.11 * sgn) - hy / 2), hx, hy, fc=ecol, ec="none", zorder=4))
        else:
            ax.add_patch(Rectangle((X(u) - hx / 2, Y(v) - hy / 2), hx, hy, fc="#aaaaaa", ec="none", zorder=4))
    for name, u, v in (("BC11", 2.72, 0.5), ("BC14", 5.25, 0.65), ("BC20", 8.5, 0.32)):
        ax.text(X(u), Y(v), name, ha="center", va="center", fontsize=fs, color=style.MUTED, zorder=3)
    if ecol:
        ax.text(X(9.08), Y(-0.58), "?", ha="center", va="center", fontsize=fs + 4, color=ecol, zorder=3)
    return lambda uv: (X(uv[0]), Y(uv[1]))     # maps schematic units to inches, for arrow targets
