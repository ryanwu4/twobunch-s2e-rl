"""Make a query campaign: Impact-T + Bmad at user-given points, simulated exactly as the energy-feedback-frame training
data (energyfb_stage2c_2026-11-12). Usage and every convention: ONBOARDING.md.

  python conformal/scripts/make_query.py --name NAME --points points.csv --datasets-root DS --data-root DATA
  python conformal/scripts/make_query.py --repro-check --name NAME --datasets-root DS --data-root DATA
  python conformal/scripts/make_query.py --template points.csv     # header + one row at the baseline, full precision

-> DS/NAME/{campaign.yaml, design_check.json, points.csv|json}
   DATA/NAME/{manifest.json, l0af_reference.json, beams/<golden key>/}; the campaign driver writes the rest there.
Then: conformal/scripts/launch_campaign_energyfb.sh DS/NAME <commit> [--workers N]

The campaign keeps every data-defining key of the reference campaign's config.yaml (physics). It differs only in the
design (the points, or for --repro-check the reference's 4 picked rows), the saved planes (MFFF, XTCAVF, PENT), purpose,
name, output_dir and n_workers. Two files come from the reference instead of being regenerated, so a query is tracked
from the same inputs as training: l0af_reference.json (the pinned L0AF phase) and the golden-injector beam (it sets every
row's arrival-time reference, and golden-injector rows are tracked from it).
"""
import argparse
import hashlib
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_design import NOT_PHYSICS  # noqa: E402
from repro_check import KINDS, pick_rows  # noqa: E402

REFERENCE = Path("/home/rwu4/photoinjector-rl/twobunch-s2e-rl/data/energyfb_stage2c_2026-11-12")
PLANES = ["MFFF", "XTCAVF", "PENT"]
# training drew each right-side sextupole as left + U(-300, 300) kG (xtcav-gpsr-tuning stageG_stage1_make.draw)
BAND = {f"{s}ERkG": [f"{s}ELkG", 300.0] for s in ("S1", "S2", "S3")}


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--template", help="write a points csv (the 35 knob names + tag) with one row at the baseline, exit")
    ap.add_argument("--name")
    ap.add_argument("--points", help="csv (header = the 35 knob names [+ tag, linac_id]) or json list of dicts")
    ap.add_argument("--repro-check", action="store_true", help="re-run 4 reference rows instead (compare with repro_check.py)")
    ap.add_argument("--datasets-root", help="where DS/NAME/campaign.yaml goes")
    ap.add_argument("--data-root", help="where the simulation output DATA/NAME/ goes")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--reference", default=str(REFERENCE), help="data dir of the training campaign whose physics is copied")
    a = ap.parse_args()
    if a.template:
        return write_template(a.template, Path(a.reference))
    if bool(a.points) == a.repro_check or not (a.name and a.datasets_root and a.data_root):
        sys.exit("give --name, --datasets-root, --data-root and exactly one of --points / --repro-check")

    from twobunch_s2e_rl.artifacts import git_state
    from twobunch_s2e_rl.datagen.injector_campaign import atomic_write, injector_points, make_rows
    from twobunch_s2e_rl.datagen.sweep_params import resolve_sweep_set
    from twobunch_s2e_rl.sim import injector as sim_inj

    ref = Path(a.reference)
    ds, out = Path(a.datasets_root).resolve() / a.name, Path(a.data_root).resolve() / a.name
    for d in (ds, out):
        if d.exists():
            sys.exit(f"{d} exists; pick a new --name")
    ref_cfg = yaml.safe_load((ref / "config.yaml").read_text())
    ref_rows = json.loads((ref / "manifest.json").read_text())
    physics = {k: v for k, v in ref_cfg.items() if k not in NOT_PHYSICS}
    cfg = {"name": a.name, "purpose": "reproduction_check" if a.repro_check else "calibration", "output_dir": str(out),
           "n_workers": a.workers, "save_beams_at": PLANES, **physics}
    ds.mkdir(parents=True)
    if a.repro_check:
        cfg["design"] = ref_cfg["design"]                  # kept for the Tao seeds; the manifest is the picked rows
        rows = [{**r, "idx": i, "source_idx": r["idx"]} for i, r in enumerate(pick_rows(ref, KINDS["energyfb_stage2"]))]
        header = (f"# Reproduction check: 4 rows of {ref.name} re-run with this setup; compare bit for bit with\n"
                  f"#   python conformal/scripts/repro_check.py compare {ds} --source {ref}\n")
    else:
        pts = ds / f"points{Path(a.points).suffix}"
        shutil.copy2(a.points, pts)
        skeys = resolve_sweep_set(ref_cfg["sweep_set"])[0]
        fixed = {k: v for k, v in ref_rows[0]["knobs"].items() if k not in skeys}
        assert all({k: r["knobs"][k] for k in fixed} == fixed for r in ref_rows), "reference rows differ in a held knob"
        cfg["design"] = {"seed": ref_cfg["design"]["seed"], "query": {"points": str(pts), "fixed_knobs": fixed, "band": BAND}}
        rows = make_rows(cfg)
        header = f"# Query campaign (make_query.py): physics = {ref.name}/config.yaml key by key; design = the points file.\n"
    (ds / "campaign.yaml").write_text(header + yaml.safe_dump(cfg, sort_keys=False))

    # simulation inputs taken from the reference, not regenerated
    out.mkdir(parents=True)
    shutil.copy2(ref / "l0af_reference.json", out / "l0af_reference.json")
    golden = json.loads((ref / "campaign.json").read_text())["fixed"]["injector"]["reference_cache_key"]
    (out / "beams" / golden).mkdir(parents=True)
    for f in ("beam_L0AFEND.h5", "injector_info.json"):          # not the folder's inputs/ or a stale error.txt
        shutil.copy2((ref / "beams" / golden / f).resolve(), out / "beams" / golden / f)
    text = json.dumps(rows, indent=1)                  # exactly what build_manifest would write
    atomic_write(out / "manifest.json", text)

    outside = {r["idx"]: r["outside_box"] for r in rows if "outside_box" in r}
    inj, l0af = ref_cfg["injector"], json.loads((out / "l0af_reference.json").read_text())
    key = lambda p: sim_inj.cache_key(sim_inj.resolve_settings({**p, "hammersley_burnin": int(inj["hammersley_burnin"])}),
                                      int(inj["n_particles"]), int(inj["grid"]), l0af)
    n_new = sum(key(p) != golden for p in injector_points(rows).values())     # the golden beam is already there
    check = {
        "dataset": a.name, "purpose": cfg["purpose"], "campaign_yaml_sha256": sha256(ds / "campaign.yaml"),
        "generator": git_state(),
        "reference": str(ref), "reference_config_sha256": sha256(ref / "config.yaml"),
        "physics_matches_reference": all(cfg[k] == v for k, v in physics.items()),
        "l0af_reference_sha256": sha256(out / "l0af_reference.json"), "golden_beam": golden,
        "points_sha256": None if a.repro_check else sha256(pts),
        "rows": len(rows), "blocks": dict(Counter(r["block"] for r in rows)), "impact_beams": len(injector_points(rows)),
        "impact_beams_to_generate": n_new,
        "rows_outside_training_box": outside,
        "manifest_sha256": hashlib.sha256(text.encode()).hexdigest(),
    }
    (ds / "design_check.json").write_text(json.dumps(check, indent=1) + "\n")
    print(f"{ds}\n  {len(rows)} rows, {n_new} Impact-T beams (~1 core-h each), {len(rows)} Bmad rows (~0.4 core-h each); "
          f"{len(outside)} rows outside the training box / band")
    print(f"  launch: conformal/scripts/launch_campaign_energyfb.sh {ds} <commit> --workers N")


def write_template(path, ref: Path):
    """Points csv with the reference campaign's 35 knob names and one row at its baseline (linac: the sweep set's
    operating point; injector: the golden beam's values), written at full precision, so it can be copied and edited."""
    import csv
    from twobunch_s2e_rl.datagen.sweep_params import injector_golden, resolve_sweep_set

    cfg = yaml.safe_load((ref / "config.yaml").read_text())
    keys, _, _, base = resolve_sweep_set(cfg["sweep_set"])
    golden = injector_golden(resolve_sweep_set(cfg["injector_sweep_set"])[0])
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(keys + ["tag"])
        w.writerow([repr(float(base.get(k, golden.get(k)))) for k in keys] + ["baseline"])
    print(f"wrote {path}: {len(keys)} knobs, one baseline row")


if __name__ == "__main__":
    main()
