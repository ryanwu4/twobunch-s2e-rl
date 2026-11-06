"""Validate the MFFF re-referencing against Bmad. Per campaign row: back-track its saved XTCAVF beam (all particles)
to MFFF with the Cheetah inverse (xtcav_segment.mfff), set the row's full lattice settings in Tao, track the MFFF
beam MFFF -> XTCAVF in Bmad, and compare particle by particle with the saved XTCAVF beam. Also compares the row's
FF quad k1 / kicker kicks read back from Tao with the spec's knob maps, and the lattice reference energy at MFFF.
Runs under bmad-qpad-dev with the vendored cheetah.

  PYTHONPATH=src:../../.vendor/cheetah084 python scripts/validate_mfff_backtrack.py [rows per campaign]
-> results/mfff_validation.json
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

import FACET2_S2E as qs
from pmd_beamphysics import ParticleGroup

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from twobunch_s2e_rl.sim.bmad import merged_settings  # noqa: E402
from xtcav_segment.convert import beam_to_cloud, cloud_to_beam  # noqa: E402
from xtcav_segment.mfff import FF_KNOBS, ff_segment  # noqa: E402
from xtcav_segment.segment import load_spec, spec_path  # noqa: E402

ROOT = "/home/rwu4/photoinjector-rl/FACET2-S2E"
DATA = Path("/home/rwu4/photoinjector-rl/twobunch-s2e-rl/data")
CAMPAIGNS = ["xtcav23_full", "injector_full", "widebox_2026-10-30", "stageF_2026-11-04"]
C = 299792458.0


def cloud_of(P):
    return np.stack([P.x, P.y, P.z, P.px, P.py, P.pz], axis=1)


def main():
    n_per = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    spec = load_spec(spec_path("mfff_xtcavf"))
    E = spec["meta"]["ref_energy_eV"]
    t_ref_mfff = spec["meta"]["start_ref_time_s"]
    import yaml
    out = []
    tao, base = None, None
    for camp in CAMPAIGNS:
        d = DATA / camp
        cfg = yaml.safe_load((d / "config.yaml").read_text()) if (d / "config.yaml").exists() else {}
        js = sorted(d.glob("sample_*[0-9].json"))
        rng = np.random.default_rng(0)
        for j in rng.choice(len(js), size=n_per, replace=False):
            rec = json.loads(js[j].read_text())
            h5 = js[j].with_name(js[j].stem + "_XTCAVF.h5")
            if not rec.get("success") or not h5.exists():
                continue
            if tao is None:
                base = qs.loadConfig("/" + cfg.get("baseline_config", "setLattice_configs/2024-10-14_twoBunch_baseline.yml"), ROOT)
                tao = qs.initializeTao(filePath=ROOT, inputBeamFilePathSuffix=base["inputBeamFilePathSuffix"], csrTF=False,
                                       numMacroParticles=1e3, scratchPath=tempfile.mkdtemp(), randomizeFileNames=True)
            settings = merged_settings(base, rec.get("fixed_overrides", {}), rec["knobs"])
            settings = {k: v for k, v in settings.items() if k != "trackEnd"}
            P0 = ParticleGroup(str(h5))
            c0 = torch.tensor(cloud_of(P0), dtype=torch.float64)
            kn = {k: torch.tensor([float(rec["knobs"][k])], dtype=torch.float64) for k in FF_KNOBS}
            b = cloud_to_beam(c0.unsqueeze(0), E, torch.ones(1, len(P0.x), dtype=torch.float64))
            cm = beam_to_cloud(ff_segment(spec, kn, -1).track(b))[0].numpy()
            data = {k: np.asarray(getattr(P0, k), float).copy() for k in ("x", "y", "z", "px", "py", "pz", "weight")}
            data.update(x=cm[:, 0], y=cm[:, 1], z=cm[:, 2], px=cm[:, 3], py=cm[:, 4], pz=cm[:, 5])
            data.update(t=t_ref_mfff - cm[:, 2] / C, status=np.ones(len(cm), int), species="electron")
            Pm = ParticleGroup(data=data)
            qs.setLattice(tao, **settings)
            readback = {k: float(tao.ele_gen_attribs(m["element"])[m["attr"].upper()]) for k, m in spec["meta"]["knob_maps"].items()}
            mapped = {k: m["slope"] * float(rec["knobs"][k]) + m["offset"] for k, m in spec["meta"]["knob_maps"].items()}
            e_mfff = float(tao.ele_gen_attribs("MFFF")["E_TOT"]) if "E_TOT" in tao.ele_gen_attribs("MFFF") else float("nan")
            qs.makeBeamActiveBeamFile(Pm, tao=tao)
            tao.cmd("reinit beam")
            qs.trackBeam(tao, ROOT, trackStart="MFFF", trackEnd="XTCAVF", **settings)
            P1 = qs.getBeamAtElement(tao, "XTCAVF")
            c1 = cloud_of(P1)
            n = min(len(c1), len(c0))
            diff = (c1[:n] - c0.numpy()[:n]) / c0.numpy().std(0)
            r = {"campaign": camp, "sample": js[j].name, "n_in": len(c0), "n_out": len(c1),
                 "max_abs_diff_over_std": np.abs(diff).max(0).tolist(), "rms_diff_over_std": np.sqrt((diff ** 2).mean(0)).tolist(),
                 "centroid_diff_um_or_eV": (c1[:n].mean(0) - c0.numpy()[:n].mean(0)).tolist(),
                 "sigma_ratio": (c1[:n].std(0) / c0.numpy()[:n].std(0)).tolist(),
                 "attr_rel_err": {k: (readback[k] - mapped[k]) / (abs(mapped[k]) or 1.0) for k in readback},
                 "E_ref_MFFF_eV": e_mfff, "L3EnergyOffset": float(settings.get("L3EnergyOffset", 0.0))}
            out.append(r)
            print(f"{camp:22s} {js[j].name}: n {len(c0)}->{len(c1)}  rms diff/std {np.round(r['rms_diff_over_std'], 4).tolist()}  "
                  f"sigma ratio {np.round(r['sigma_ratio'], 4).tolist()}  attr err max {max(abs(v) for v in r['attr_rel_err'].values()):.1e}  "
                  f"E_ref(MFFF) {e_mfff:.6g}", flush=True)
    p = Path(__file__).resolve().parents[1] / "results" / "mfff_validation.json"
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    print(f"-> {p}")


if __name__ == "__main__":
    main()
