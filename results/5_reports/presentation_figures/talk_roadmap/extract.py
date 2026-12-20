"""Collect the data behind the roadmap glyphs into out/roadmap_data.npz (CPU, ~1 min).

    cd results/5_reports/presentation_figures/talk_roadmap
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 ~/miniconda3/envs/slac-rl/bin/python extract.py

Matched E331 data (run 16022, the steps in STEPS) at the reference fitted state E331_H_long_nolatent_norowcorr_r2_cont:
  - the Nov 25 model's (c_h_long_nolatent_ema) calibrated 6D region at each step's inputs: points of the 6D ball of the
    conformal card's radius (90 % of calibration settings keep >= 95 % of their electrons inside), pushed through the
    flow, drive and witness
  - the flow's own samples at those inputs
  - the Bmad re-tracking of the fitted state (probe), drive and witness, in the model's coordinates
  - the measured DTOTR2 image of the step (the fit's no-row-correction targets; E331 runs have one TCAV sign)
Trajectory: closed-loop trajectory TRAJ of closedloop_s0_2026-11-27 (the deployed-style policy with Bmad in the loop):
the detuned start before control ('start', 'redetune' rows) and the 24 controlled 'step' rows, model spacing (median of
8 draws) and Bmad spacing from Jessie's batch-1 scores, and the per-step conformal half-width from her pooled
trajectory-CP analysis (both closed-loop sets). Her files are copied in conformal/data/traj_cp_jdong_2026-11-29.
Only (z, pz) of the clouds is kept.
"""
import ast
import json
from pathlib import Path

import numpy as np
import torch
from pmd_beamphysics import ParticleGroup
from twobunch_cnf import load_model
from twobunch_cnf.beam_io import stack_coords

ROOT = Path("/home/rwu4/photoinjector-rl")
XG = ROOT / "xtcav-gpsr-tuning"
MODEL = XG / "models/c_h_long_nolatent_ema"
CARD = XG / "results/stageG/latent_test/card/c_h_long_nolatent_ema/report.json"
PROBE = XG / "data/s2e_efb_probe_E331_nolatent_norowcorr_r2_cont"
RUN, STEPS = "16022", (2, 5, 8, 15, 19, 23, 26)
TARGETS = XG / f"results/stageE/{RUN}/targets_rowref_none_streak0.6.npz"
CLOSED_LOOP = ROOT / "twobunch-s2e-rl/conformal/data/closedloop_s0_2026-11-27"
TRAJ_CP = ROOT / "twobunch-s2e-rl/conformal/data/traj_cp_jdong_2026-11-29"   # copy of Jessie's trajectory-CP files
TRAJ = 6
N_BALL, N_FLOW = 40000, 3000
OUT = Path(__file__).resolve().parent / "out/roadmap_data.npz"
ZPZ = [2, 5]                  # cloud columns x, y, z, px, py, pz

torch.set_num_threads(8)
flow = load_model(str(MODEL), device="cpu").flow.eval()
keys = list(flow.hparams.knob_keys)
lo, hi = flow.knob_low.double(), flow.knob_high.double()
card = json.load(open(CARD))["region"]
radius = {0: card["6d_drive"]["threshold"], 1: card["6d_witness"]["threshold"]}


def norm(knobs):
    return ((knobs - lo) / (hi - lo)).float()


@torch.no_grad()
def region(knobs, k, seed):
    """Flow image of N_BALL uniform points in the 6D ball of the card's radius, (n, 6) in m and eV/c."""
    g = torch.Generator().manual_seed(seed)
    h = flow._encode(norm(knobs), k)            # no beam latent in this model
    mu, L = flow._whiten(h, k)
    d = torch.randn(N_BALL, 6, generator=g)
    pts = d / d.norm(dim=1, keepdim=True) * torch.rand(N_BALL, 1, generator=g) ** (1 / 6) * radius[k]
    w, _ = flow._forward_enc(pts, h.expand(N_BALL, -1))
    mean, std = flow._scaler(k)
    return ((mu + w @ L[0].T) * std + mean).double().numpy()


@torch.no_grad()
def flow_samples(knobs, k, seed):
    return flow.sample_bunch(norm(knobs), k, N_FLOW, generator=torch.Generator().manual_seed(seed))[0].double().numpy()


def probe_inputs(sample):
    pool = {}
    for field in ("knobs", "linac_knobs", "injector_settings", "fixed_overrides"):
        v = sample.get(field)
        pool.update(ast.literal_eval(v) if isinstance(v, str) else (v or {}))
    return torch.tensor([[float(pool[k]) for k in keys]], dtype=torch.float64)


out = {"radius": [radius[0], radius[1]], "steps": list(STEPS)}
probe = json.load(open(PROBE / "probe.json"))
rows = probe["rows"] if isinstance(probe["rows"], list) else ast.literal_eval(probe["rows"])
rows = {r["step"]: r for r in rows if r["run"] == RUN}
targets = np.load(TARGETS, allow_pickle=True)
sign = int(np.argmax(targets["images"].sum(axis=(0, 2, 3))))
for step in STEPS:
    r = rows[step]                                       # probe 'step' = 0-based index into the target arrays
    sample = json.load(open(PROBE / f"sample_{r['idx']:05d}.json"))
    knobs = probe_inputs(sample)
    P = ParticleGroup(str(PROBE / f"sample_{r['idx']:05d}_MFFF.h5"))
    w = np.unique(P.weight)                              # drive = higher weight
    bmad = {0: P[P.weight == w[-1]], 1: P[P.weight == w[0]]}
    for k, bunch in ((0, "drive"), (1, "witness")):
        out[f"s{step}_{bunch}_region"] = region(knobs, k, 20 + k)[:, ZPZ]
        out[f"s{step}_{bunch}_flow"] = flow_samples(knobs, k, 3 + k)[:, ZPZ]
        out[f"s{step}_{bunch}_bmad"] = stack_coords(bmad[k])[:, ZPZ].astype(np.float64)
    out[f"s{step}_image"] = targets["images"][step, sign]
    out[f"s{step}_scan_deg"] = r["scan_deg"]
    print(f"step {step}: scan {r['scan_deg']:+.2f} deg, Bmad drive/witness {len(bmad[0].x)}/{len(bmad[1].x)}")

traj_rows = [r for r in map(json.loads, open(CLOSED_LOOP / "rows.jsonl")) if r["traj"] == TRAJ]
scores = np.load(TRAJ_CP / "batch1_c_h_long_nolatent_ema_scores.npz", allow_pickle=True)
q = np.load(TRAJ_CP / "pooled_nolatent.npz")["bunch_spacing__per_step_q"]
by_row = {int(r): i for i, r in enumerate(scores["rows"])}
for key, labels in (("traj_pre", ("start", "redetune")), ("traj", ("step",))):   # 'step' as in traj_coverage.py
    idx = [by_row[r["row"]] for r in traj_rows if r["label"] in labels]
    out[f"{key}_bmad_um"] = scores["true"][idx, 0] * 1e6
    out[f"{key}_model_um"] = np.median(scores["pred"][idx, :, 0], axis=1) * 1e6
out["traj_q_um"] = q * 1e6
out["traj_goal_um"] = np.load(CLOSED_LOOP / "trajectories.npz")["goal_bunch_spacing"][TRAJ] * 1e6
inside = np.abs(out["traj_bmad_um"] - out["traj_model_um"]) <= out["traj_q_um"]
print(f"trajectory {TRAJ}: start {out['traj_pre_bmad_um'].round(1)} um, goal {out['traj_goal_um']:.1f} um, "
      f"{len(inside)} steps, {inside.sum()} inside the per-step band")

OUT.parent.mkdir(exist_ok=True)
np.savez_compressed(OUT, **out)
print("wrote", OUT)
