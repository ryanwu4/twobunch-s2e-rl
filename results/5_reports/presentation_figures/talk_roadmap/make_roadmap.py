"""Talk roadmap: the surrogate maps the machine state and the control knobs to a predicted beam; RL closes the loop
to the knobs, refit closes it to the machine state; uncertainty is the calibrated region and band on the prediction.

    cd results/5_reports/presentation_figures/talk_roadmap
    ~/miniconda3/envs/slac-rl/bin/python extract.py        # once: out/roadmap_data.npz
    ~/miniconda3/envs/slac-rl/bin/python make_roadmap.py

Writes to out/ (300 dpi, 4000 px wide, an untitled 16:9 slide down to the footer rule):
  roadmap_full.png                      summary (end slide)
  roadmap_{surrogate,uncertainty,rl,refit}.png   section headers: the summary with everything else grayed out
  roadmap_matched_steps.png             measured image over the model's region along the E331 scan (backup)
The prediction, the surrogate's samples and the measured image are all E331 run 16022, step STEP.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import beamline
import glyphs
import style
from style import FS

D = np.load(Path(__file__).resolve().parent / "out/roadmap_data.npz", allow_pickle=True)
STEP = 19

BEAMLINE = dict(x0=0.7, sx=1.19, y0=5.45, sy=0.95)
SURR, PRED = (4.25, 2.95, 4.83, 1.85), (4.35, 0.1, 4.63, 2.6)
POLICY, MEASURED = (2.45, 0.78, 1.65, 1.2), (9.23, 0.78, 1.65, 1.2)
LIT = {None: {"errors", "knobs", "to_surr", "surr", "to_pred", "pred", "rl", "refit"},
       "surrogate": {"errors", "knobs", "to_surr", "surr"},
       "uncertainty": {"pred", "to_pred"},
       "rl": {"knobs", "to_surr", "surr", "to_pred", "pred", "rl"},
       "refit": {"errors", "to_surr", "surr", "to_pred", "pred", "refit"}}


def roadmap(section=None):
    lit = LIT[section]
    fig, bg = style.canvas()
    at = beamline.draw(bg, **BEAMLINE, errors_lit="errors" in lit, knobs_lit="knobs" in lit)

    x, y, w, h = SURR
    style.box(bg, SURR, "Surrogate", edge=style.MODEL)
    glyphs.surrogate(style.inset(fig, x + 0.15 + 0.06 * (w - 0.3), y + 0.12, 0.88 * (w - 0.3), h - 0.74), D, STEP)
    x, y, w, h = PRED
    style.box(bg, PRED, "Predicted beam", edge=style.MODEL)
    ix, iy, iw, ih = x + 0.15, y + 0.12, w - 0.3, h - 0.74
    glyphs.region(style.inset(fig, ix + 0.12 * iw, iy + 0.47 * ih, 0.76 * iw, 0.53 * ih), D, STEP)
    glyphs.trajectory(style.inset(fig, ix + 0.08, iy + 0.03, iw - 0.12, 0.41 * ih), D)

    arrow = lambda k: style.ARROW if k in lit else style.DIM  # noqa: E731
    xm = SURR[0] + SURR[2] / 2
    style.curve(bg, [(xm, 4.98), (xm, SURR[1] + SURR[3])], arrow("to_surr"))
    style.curve(bg, [(xm, SURR[1]), (xm, PRED[1] + PRED[3])], arrow("to_pred"))

    rl = style.RL if "rl" in lit else style.DIM
    refit = style.REFIT if "refit" in lit else style.DIM
    style.curve(bg, [(PRED[0], 1.38), (1.65, 1.38), (2.0, 4.0), at(beamline.L1_HIT)], rl, lw=3)
    style.curve(bg, [(PRED[0] + PRED[2], 1.38), (11.65, 1.38), (11.35, 3.9), at(beamline.BC20_HIT)], refit, lw=3)
    style.box(bg, POLICY, edge=rl)
    glyphs.policy(bg, POLICY[0] + POLICY[2] / 2, POLICY[1] + POLICY[3] / 2 + 0.02, 0.42, rl)
    x, y, w, h = MEASURED
    glyphs.measured(style.inset(fig, x + 0.06, y + 0.06, w - 0.12, h - 0.12), D, STEP)
    style.box(bg, MEASURED, edge=refit)
    style.text(bg, POLICY[0] + POLICY[2] / 2, 0.45, "policy", FS["label"], style.MUTED if "rl" in lit else style.DIM)
    style.text(bg, x + w / 2, 0.45, "measured", FS["label"], style.MUTED if "refit" in lit else style.DIM)
    style.text(bg, 3.25, 3.0, "RL", FS["loop"], rl)
    style.text(bg, 10.1, 3.0, "refit", FS["loop"], refit)

    grayed = [r for k, r in (("surr", SURR), ("pred", PRED), ("rl", POLICY), ("refit", MEASURED)) if k not in lit]
    if section == "uncertainty":
        grayed.append((0.5, 4.85, 12.3, 2.0))       # the beamline
    style.gray_out(fig, grayed)
    return style.save(fig, f"roadmap_{section or 'full'}")


def matched_steps():
    steps = [int(s) for s in D["steps"]]
    fig, axs = plt.subplots(2, len(steps), figsize=(2.6 * len(steps), 5.2))
    for j, step in enumerate(steps):
        glyphs.measured(axs[0, j], D, step)
        axs[0, j].axis("off")
        axs[0, j].set_title(f"step {step}, scan {float(D[f's{step}_scan_deg']):+.2f}°", color=style.INK, fontsize=12)
        glyphs.region(axs[1, j], D, step, n_bmad=3000, dot=0.5)
        axs[1, j].set_xticks([])
        axs[1, j].set_yticks([])
        for sp in axs[1, j].spines.values():
            sp.set_color(style.EDGE)
    fig.tight_layout()
    return style.save(fig, "roadmap_matched_steps")


if __name__ == "__main__":
    for section in LIT:
        roadmap(section)
    matched_steps()
