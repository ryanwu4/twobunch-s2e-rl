"""Re-reference a pooled XTCAVF table to the MFFF output plane (Stage G, Ryan 11-05).

Every row's saved XTCAVF clouds (both bunches, P particles) are tracked back to MFFF through that row's own FF optics
(xtcav_segment.mfff, the exact inverse of the forward stretch; validated against Bmad by
validate_mfff_backtrack.py). Absent bunches (all-zero padding) stay zero. The knob frame drops the seven knobs now in
the segment (FF_KNOBS) and adds the BC20 inputs the old campaigns held fixed: the right-minus-left sextupole
differences S1ER_dkG / S2ER_dkG / S3ER_dkG (0 in every old row, symmetric strengths) and the BC20 launch quads
Q19851kG / Q19871kG (the campaigns' fixed_overrides). Their boxes are the BC20 block's (stageG_make_bc20_block.py).

The truth table (full-particle spacing, drive sigma_z, centroids) is carried to MFFF without the raw beams:
  centroids  the XTCAVF truth centroid tracked back as one particle, plus the chromatic correction
             mean(back(P cloud)) - back(mean(P cloud)) estimated on the stored cloud;
  spacing, drive sigma_z  the XTCAVF truth plus the change measured on the stored cloud (path length only).

z is re-centred to the whole beam's charge-weighted mean (the campaigns' saved-beam convention at every plane, so the
re-referenced rows share the frame of beams saved at MFFF); the shift is the charge-weighted mean of the per-particle
path-length change, applied to the clouds and the truth centroids.

The scaler (drive / witness mean, std) is copied from --scaler-ckpt (the warm-start checkpoint), so that a
warm-started model and the table agree. A from-scratch MFFF model would recompute it.

  PYTHONPATH=src python scripts/rereference_pool_mfff.py --table processed/xtcav24f_pool_P4096_2026-11-05.h5 \
      --scaler-ckpt <ckpt> --out processed/xtcav24g_mfff_pool_P4096_2026-11-05.h5
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from xtcav_segment.convert import beam_to_cloud, cloud_to_beam  # noqa: E402
from xtcav_segment.mfff import FF_KNOBS, ff_segment  # noqa: E402
from xtcav_segment.segment import load_spec, spec_path  # noqa: E402

LAUNCH_FIXED = {"Q19851kG": -63.76368742523523, "Q19871kG": 42.49972197426665}
NEW_KNOBS = {"S1ER_dkG": (-300.0, 300.0, 0.0), "S2ER_dkG": (-300.0, 300.0, 0.0), "S3ER_dkG": (-300.0, 300.0, 0.0),
             "Q19851kG": (LAUNCH_FIXED["Q19851kG"] * 1.12, LAUNCH_FIXED["Q19851kG"] * 0.88, LAUNCH_FIXED["Q19851kG"]),
             "Q19871kG": (LAUNCH_FIXED["Q19871kG"] * 0.88, LAUNCH_FIXED["Q19871kG"] * 1.12, LAUNCH_FIXED["Q19871kG"])}


def back(spec, E, kn, cloud, dev):
    b = cloud_to_beam(cloud, E, torch.ones(cloud.shape[:-1], dtype=torch.float64, device=dev), device=dev)
    return beam_to_cloud(ff_segment(spec, kn, -1, device=dev).track(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--scaler-ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    src, out = Path(a.table), Path(a.out)
    norm = json.loads(src.with_name(src.stem + "_norm.json").read_text())
    spec = load_spec(spec_path("mfff_xtcavf"))
    E, dev = float(spec["meta"]["ref_energy_eV"]), a.device
    keys = list(norm["knob_keys"])
    keep = [k for k in keys if k not in FF_KNOBS]
    new_keys = keep + list(NEW_KNOBS)
    ck = torch.load(a.scaler_ckpt, map_location="cpu", weights_only=False)["state_dict"]
    scaler = {k: ck[k].tolist() for k in ("drive_mean", "drive_std", "witness_mean", "witness_std")}
    lo = [norm["knob_low"][keys.index(k)] for k in keep] + [v[0] for v in NEW_KNOBS.values()]
    hi = [norm["knob_high"][keys.index(k)] for k in keep] + [v[1] for v in NEW_KNOBS.values()]
    norm_out = {**norm, "knob_keys": new_keys, "knob_low": lo, "knob_high": hi, **scaler, "treaty_point": "MFFF", "sweep_set": "xtcav24g_mfff",
                "rereferenced_from": str(src), "rereference": "xtcav_segment.mfff back-tracking (FF optics per row)"}

    with h5py.File(src, "r") as f, h5py.File(out.with_suffix(".tmp.h5"), "w") as g:
        for k, v in f.attrs.items():
            g.attrs[k] = v
        g.attrs["treaty_point"] = "MFFF"
        N = f["knobs"].shape[0]
        for name in f:
            if name not in ("drive_parts", "witness_parts", "knobs"):
                f.copy(name, g)
        K = f["knobs"][...].astype(np.float64)
        K_new = np.concatenate([K[:, [keys.index(k) for k in keep]],
                                np.tile([v[2] for v in NEW_KNOBS.values()], (N, 1))], axis=1).astype(np.float32)
        g.create_dataset("knobs", data=K_new)
        present = {"drive_parts": f["drive_present"][...], "witness_parts": f["witness_viable"][...]}
        for name in ("drive_parts", "witness_parts"):
            g.create_dataset(name, shape=f[name].shape, dtype=np.float32, chunks=(1,) + f[name].shape[1:])
        stats = {b: {"mean_x": np.zeros((N, 6)), "mean_m": np.zeros((N, 6)), "back_mean": np.zeros((N, 6)),
                     "sz_x": np.zeros(N), "sz_m": np.zeros(N)} for b in ("drive_parts", "witness_parts")}
        # whole-beam charge weights for the z re-centring (the campaigns save each plane's beam with its charge-weighted
        # mean z at 0): bunch charge at the table's plane = T * full charge (injected, else the reference point's,
        # else the table's full charge)
        qfull = {}
        for b, pre in (("drive_parts", "drive"), ("witness_parts", "witness")):
            q = f[f"{pre}_q_in_nC"][...].astype(np.float64)
            q = np.where(np.isfinite(q), q, f[f"{pre}_q_ref_nC"][...].astype(np.float64))
            q = np.where(np.isfinite(q), q, float(norm[f"{pre}_full_charge_nC"]))
            qfull[b] = q * f[f"{pre}_frac"][...].astype(np.float64)
        shift = np.zeros(N)
        with torch.no_grad():
            for i0 in range(0, N, a.chunk):
                sl = slice(i0, min(N, i0 + a.chunk))
                kn = {k: torch.tensor(K[sl, keys.index(k)], dtype=torch.float64, device=dev) for k in FF_KNOBS}
                clouds, dz_num, dz_den = {}, np.zeros(sl.stop - sl.start), np.zeros(sl.stop - sl.start)
                for name in ("drive_parts", "witness_parts"):
                    c = torch.tensor(f[name][sl].astype(np.float64), device=dev)
                    ok = torch.tensor(present[name][sl], device=dev) & (c[..., 5] > 0).all(-1)
                    cm = torch.zeros_like(c)
                    if ok.any():
                        sub = {k: v[ok] for k, v in kn.items()}
                        cm[ok] = back(spec, E, sub, c[ok], dev)
                        mean_x = c[ok].mean(1)
                        bm = back(spec, E, sub, mean_x.unsqueeze(1), dev)[:, 0]
                        s = stats[name]
                        okn = ok.cpu().numpy()
                        idx = np.arange(sl.start, sl.stop)[okn]
                        s["mean_x"][idx] = mean_x.cpu().numpy()
                        s["mean_m"][idx] = cm[ok].mean(1).cpu().numpy()
                        s["back_mean"][idx] = bm.cpu().numpy()
                        s["sz_x"][idx] = c[ok][..., 2].std(1).cpu().numpy()
                        s["sz_m"][idx] = cm[ok][..., 2].std(1).cpu().numpy()
                        w = qfull[name][sl][okn]
                        dz_num[okn] += w * (c[ok][..., 2] - cm[ok][..., 2]).mean(1).cpu().numpy()
                        dz_den[okn] += w
                    assert torch.isfinite(cm).all(), f"non-finite back-tracked particles in rows {sl}"
                    clouds[name] = (cm, ok)
                # the per-particle path-length change dz is small and smooth, so its mean over the stored cloud is a
                # low-noise estimate of the shift that re-centres the whole beam (unlike the cloud's own mean z)
                S = np.where(dz_den > 0, dz_num / np.maximum(dz_den, 1e-30), 0.0)
                shift[sl] = S
                for name, (cm, ok) in clouds.items():
                    cm[..., 2] = torch.where(ok[:, None], cm[..., 2] + torch.tensor(S, device=dev)[:, None], cm[..., 2])
                    g[name][sl] = cm.cpu().numpy().astype(np.float32)
                print(f"  rows {sl.stop}/{N}", flush=True)
    out.with_suffix(".tmp.h5").rename(out)
    out.with_name(out.stem + "_norm.json").write_text(json.dumps(norm_out, indent=2))

    tsrc = src.with_name(src.stem + "_truth.h5")
    if tsrc.exists():
        with h5py.File(tsrc, "r") as t, h5py.File(out.with_name(out.stem + "_truth.h5"), "w") as u:
            for k, v in t.attrs.items():
                u.attrs[k] = v
            u.attrs["rereferenced"] = "MFFF: centroids back-tracked as one particle + cloud chromatic correction; spacing / sigma_z + cloud change"
            for nm, b in (("drive_centroid", "drive_parts"), ("witness_centroid", "witness_parts")):
                tc = t[nm][...]
                s = stats[b]
                ok = np.isfinite(tc).all(1)
                has_cloud = s["mean_x"][:, 5] > 0              # rows whose stored cloud is all-zero padding: no correction
                res = np.full_like(tc, np.nan)
                if ok.any():
                    kn = {k: torch.tensor(K[ok, keys.index(k)], dtype=torch.float64) for k in FF_KNOBS}
                    tb = back(spec, E, kn, torch.tensor(tc[ok], dtype=torch.float64).unsqueeze(1), "cpu")[:, 0].numpy()
                    corr = np.where(has_cloud[ok, None], s["mean_m"][ok] - s["back_mean"][ok], 0.0)
                    res[ok] = tb + corr
                res[:, 2] = res[:, 2] + shift                      # the same whole-beam z re-centring as the clouds
                u.create_dataset(nm, data=res)
            d, w = stats["drive_parts"], stats["witness_parts"]
            dz_spacing = (d["mean_m"][:, 2] - d["mean_x"][:, 2]) - (w["mean_m"][:, 2] - w["mean_x"][:, 2])
            for nm in t:
                if nm in ("drive_centroid", "witness_centroid"):
                    continue
                v = t[nm][...].astype(np.float64)
                if nm == "bunch_spacing":
                    v = v + dz_spacing
                elif nm == "drive_sigma_z":
                    v = v + (d["sz_m"] - d["sz_x"])
                elif nm == "witness_sigma_z":
                    v = v + (w["sz_m"] - w["sz_x"])
                u.create_dataset(nm, data=v)
    print(f"-> {out} (+ _norm.json, _truth.h5): {N} rows, {len(new_keys)} knobs; dropped {list(FF_KNOBS)}, added {list(NEW_KNOBS)}")
    print(f"   z re-centring shift: median {1e6 * np.median(np.abs(shift)):.3f} um, 99 % {1e6 * np.percentile(np.abs(shift), 99):.3f} um")
    dz = np.abs(stats["drive_parts"]["sz_m"] - stats["drive_parts"]["sz_x"]) / np.maximum(stats["drive_parts"]["sz_x"], 1e-12)
    print(f"   drive sigma_z change XTCAVF -> MFFF: median {np.median(dz):.4f}, 99 % {np.percentile(dz, 99):.4f}")


if __name__ == "__main__":
    main()
