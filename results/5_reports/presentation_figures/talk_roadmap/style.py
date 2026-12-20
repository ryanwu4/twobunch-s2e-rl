"""Dark slide style for the talk roadmap figures.

Follows the Terra talk figures (omv_geothermal figstyle.py, dark theme): black surface, Manim palette, PT Serif,
rounded grey boxes, no in-figure titles. Canvas = an untitled 16:9 slide down to the deck's footer rule.
Colour follows the entity: cyan = model output and conformal sets, purple = machine state and refit,
green = control knobs and RL, white = simulation truth.
"""
from pathlib import Path

import matplotlib
import matplotlib.font_manager as fm

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"
W, H = 13.333, 6.896          # inches: slide width, top edge to just above the footer rule
DPI = 300                     # 4000 px wide, as the Terra builds

MODEL, REFIT, RL = "#58C4DD", "#B18BD0", "#83C167"
INK, MUTED, LINE, ARROW, EDGE, DIM = "#ffffff", "#bbbbbb", "#bbbbbb", "#9a9a9a", "#5c5c5c", "#3a3a3a"
FS = dict(title=20, label=17, beamline=16, loop=34)

for f in Path("/usr/share/fonts/truetype/paratype").glob("PTF*.ttf"):   # PT Serif is not in matplotlib's cache
    fm.fontManager.addfont(str(f))
matplotlib.rcParams.update({"font.family": ["PT Serif", "DejaVu Sans"], "mathtext.fontset": "dejavuserif",
                            "figure.facecolor": "black", "savefig.facecolor": "black", "axes.facecolor": "black"})


def canvas(w=W, h=H):
    """Figure plus a full-size background axes in inch coordinates."""
    fig = plt.figure(figsize=(w, h))
    bg = fig.add_axes([0, 0, 1, 1])
    bg.set_xlim(0, w)
    bg.set_ylim(0, h)
    bg.axis("off")
    return fig, bg


def inset(fig, x, y, w, h):
    """Blank axes at (x, y, w, h) inches."""
    fw, fh = fig.get_size_inches()
    ax = fig.add_axes([x / fw, y / fh, w / fw, h / fh])
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    return ax


def box(bg, r, title=None, edge=EDGE, lw=1.6, size=FS["title"]):
    x, y, w, h = r
    bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.13", fc="black", ec=edge,
                                lw=lw, zorder=2))
    if title:
        bg.text(x + w / 2, y + h - 0.32, title, ha="center", va="center", fontsize=size, color=INK, zorder=3)


def curve(bg, pts, color, lw=2.0):
    """Arrow along a straight segment (2 points) or a cubic Bezier (4 points)."""
    codes = [MPath.MOVETO] + ([MPath.CURVE4] * 3 if len(pts) == 4 else [MPath.LINETO])
    bg.add_patch(FancyArrowPatch(path=MPath(pts, codes), arrowstyle="-|>", mutation_scale=22, lw=lw, color=color,
                                 zorder=1))


def text(bg, x, y, s, size, color=INK, **kw):
    bg.text(x, y, s, fontsize=size, color=color, ha=kw.pop("ha", "center"), va="center", zorder=3, **kw)


def gray_out(fig, rects, pad=0.05):
    """Dim everything inside `rects` (x, y, w, h inches) for a section build."""
    top = fig.add_axes([0, 0, 1, 1], zorder=50)
    fw, fh = fig.get_size_inches()
    top.set_xlim(0, fw)
    top.set_ylim(0, fh)
    top.axis("off")
    top.patch.set_alpha(0)
    for x, y, w, h in rects:
        top.add_patch(FancyBboxPatch((x - pad, y - pad), w + 2 * pad, h + 2 * pad,
                                     boxstyle="round,pad=0,rounding_size=0.15", fc="black", ec="none", alpha=0.8))


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    p = OUT / f"{name}.png"
    fig.savefig(p, dpi=DPI)
    plt.close(fig)
    print("wrote", p)
    return p
