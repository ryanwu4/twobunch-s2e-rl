"""Injector campaign: inj12 / xtcav23_inj12 knob sets, the nested/crossed manifest, absolute arrival,
campaign.json, and how injector campaigns embed / merge with golden-beam campaigns in preprocess.
Pure (no Impact-T / Bmad): synthetic sample jsons, feasibility-only rows."""
import json
from pathlib import Path

import numpy as np
import pytest

from twobunch_s2e_rl.datagen import injector_campaign as ic
from twobunch_s2e_rl.datagen.sweep_params import (INJECTOR_ACTIVE_KEYS, INJECTOR_KEYS, INJECTOR_PARAMS,
                                                  SWEEP_SETS, XTCAV23_PARAMS, injector_golden,
                                                  resolve_sweep_set)
from twobunch_s2e_rl.sim import injector as inj

GOLDEN_SHA = "goldsha"


# ---------------------------------------------------------------- knob sets

def test_inj12_golden_is_the_golden_injector():
    assert inj.resolve_settings(injector_golden()) == inj.resolve_settings({})
    for k, (lo, hi, g) in INJECTOR_PARAMS.items():
        assert lo < g < hi, k
        assert g == pytest.approx(inj.golden_value(k))
    assert len(INJECTOR_KEYS) == 12 and INJECTOR_ACTIVE_KEYS[0] == "laser_timing_ps"


def test_concat_set_is_linac_then_injector_and_sweep_sets_unchanged():
    keys, lo, hi, base = resolve_sweep_set("xtcav23_inj12")
    assert keys == list(XTCAV23_PARAMS) + INJECTOR_KEYS and len(lo) == len(hi) == 35
    assert base["laser_timing_ps"] == 0.0 and base["L1PhaseSet"] == XTCAV23_PARAMS["L1PhaseSet"][2]
    assert "xtcav23_inj12" not in SWEEP_SETS and "inj12" not in SWEEP_SETS
    with pytest.raises(KeyError):
        resolve_sweep_set("inj13")


# ---------------------------------------------------------------- manifest

def _cfg(tmp_path, **design):
    d = {"seed": 7, "injector": {"golden": True, "oat": [{"laser_timing_ps": {"abs": 0.2}},
                                                         {"drive_fraction": {"abs": 0.02}}],
                                  "lhs": 5},
         "linac": {"shared": {"baseline": True, "lhs": 2}, "per_injector_lhs": 3},
         "pair_golden_frac": 0.2, "bridge": True}
    d.update(design)
    return {"name": "t", "output_dir": str(tmp_path / "camp"), "sweep_set": "xtcav23_inj12",
            "linac_sweep_set": "xtcav23", "injector_sweep_set": "inj12", "n_workers": 2,
            "injector": {"n_particles": 1000, "grid": 64, "arrival": "absolute"}, "design": d,
            "csrTF": True, "transverseWakes": True,
            "baseline_config": "setLattice_configs/2024-10-14_twoBunch_baseline.yml",
            "fixed_overrides": {"trackEnd": "PENT"}}


def test_manifest_blocks_pairing_and_bounds(tmp_path):
    rows = ic.make_rows(_cfg(tmp_path))
    blocks = [r["block"] for r in rows]
    n_inj = 1 + 2 + 5
    assert blocks.count("crossed") == n_inj * 3
    assert blocks.count("nested") == 5 * 3
    assert blocks.count("paired_golden") == 3          # round(0.2 * 15)
    assert blocks.count("bridge") == 3
    assert [r["idx"] for r in rows] == list(range(len(rows)))
    golden = injector_golden()
    # rows sharing a linac_id have identical linac knobs; each crossed linac point has every
    # injector point, incl. golden (exact paired differences)
    by_lid = {}
    for r in rows:
        by_lid.setdefault(r["linac_id"], []).append(r)
    for lid, rs in by_lid.items():
        assert all(r["knobs"] == rs[0]["knobs"] for r in rs)
        if lid < 3:
            assert sum(r["injector"] == golden and r["beam"] == "impact" for r in rs) == 1
    for r in rows:
        if r["block"] in ("paired_golden", "bridge"):
            assert r["injector"] == golden
    assert rows[1]["injector"]["laser_timing_ps"] == pytest.approx(0.2)
    assert rows[2]["injector"]["drive_fraction"] == pytest.approx(0.77)
    keys, lo, hi, _ = resolve_sweep_set("xtcav23_inj12")
    for r in rows:
        v = np.array([{**r["knobs"], **r["injector"]}[k] for k in keys])
        assert np.all(v >= np.array(lo) - 1e-12) and np.all(v <= np.array(hi) + 1e-12)
    # Impact-T beams: one per injector point (bridge/paired rows reuse)
    assert len(ic.injector_points(rows)) == n_inj
    assert ic.make_rows(_cfg(tmp_path)) == rows        # deterministic


def test_controller_region_draws(tmp_path):
    """controller_frac: exactly round(f*k) of each injector point's k nested draws come from the
    controller region (L1/L2 in the sub-box, other knobs at golden +- readback sigma, in box)."""
    from twobunch_s2e_rl.datagen.sweep_params import readback_sigma
    box = {"L1PhaseSet": [-22.5, -18.95], "L2PhaseSet": [-38.04, -33.04]}
    rows = ic.make_rows(_cfg(tmp_path, linac={"shared": {"baseline": False, "lhs": 0},
                                              "per_injector_lhs": 10, "controller_frac": 0.4,
                                              "controller_box": box},
                             injector={"golden": True, "lhs": 20}))
    nested = [r for r in rows if r["block"] == "nested"]
    keys, lo, hi, base = resolve_sweep_set("xtcav23")
    for pt in {r["injector_point"] for r in nested}:
        assert sum(r["linac_region"] == "controller" for r in nested if r["injector_point"] == pt) == 4
    ctrl = [r["knobs"] for r in nested if r["linac_region"] == "controller"]
    for k, (a, b) in box.items():
        assert all(a <= c[k] <= b for c in ctrl)
    k = "L2EnergyOffset"
    dev = np.array([c[k] - base[k] for c in ctrl]) / readback_sigma(k, base[k])
    assert 0.6 < dev.std() < 1.4 and abs(dev.mean()) < 0.5
    assert all(lo[i] <= c[key] <= hi[i] for c in ctrl for i, key in enumerate(keys))
    with pytest.raises(ValueError, match="outside the linac box"):
        ic.make_rows(_cfg(tmp_path, linac={"shared": {}, "per_injector_lhs": 2, "controller_frac": 0.5,
                                           "controller_box": {"L1PhaseSet": [-30.0, -20.0]}}))


def test_box_scale_and_manifest_written_once(tmp_path):
    rows = ic.make_rows(_cfg(tmp_path, injector={"golden": False, "lhs": 50, "box_scale": 0.5}))
    t = np.array([r["injector"]["laser_timing_ps"] for r in rows if r["block"] == "nested"])
    assert np.abs(t).max() <= 0.15 + 1e-12 and np.abs(t).max() > 0.1
    cfg = _cfg(tmp_path)
    a = ic.build_manifest(cfg)
    cfg["design"]["seed"] = 8
    assert ic.build_manifest(cfg) == a                  # reused on resume, never reshuffled


def test_row_paths_and_absolute_shift(tmp_path):
    assert ic.row_json_path(tmp_path, {"idx": 3, "beam": "impact"}).name == "sample_00003.json"
    assert ic.row_json_path(tmp_path, {"idx": 3, "beam": "golden_h5"}).name == "bridge_00003.json"
    assert ic.absolute_time_shift({"mean_t_l0afend_s": 1.38e-8 + 1.6e-13},
                                  {"mean_t_l0afend_s": 1.38e-8}) == pytest.approx(1.6e-13, rel=1e-6)


def test_centred_arrival_refused(tmp_path):
    cfg = _cfg(tmp_path)
    cfg["injector"]["arrival"] = "centred"
    p = tmp_path / "c.yaml"
    import yaml
    p.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="absolute"):
        ic.load_cfg(p)


# ---------------------------------------------------------------- embedding / merging

h5py = pytest.importorskip("h5py")
pytest.importorskip("pmd_beamphysics")
from twobunch_s2e_rl.surrogate.preprocess import preprocess  # noqa: E402

LINAC_GOLDEN = {k: v[2] for k, v in XTCAV23_PARAMS.items()}
FIXED = {"Q19851kG": -63.76, "trackEnd": "PENT"}


def _write_samples(d, rows, q_in=False):
    for r in rows:
        rec = {"idx": r["idx"], "knobs": r["knobs"], "success": True,
               "specs": {"XTCAVF": {}, "BEGBC20": {"PDrive_charge_nC": 1.2, "PWitness_charge_nC": 0.4}}}
        if q_in:
            rec["injected_charge_nC"] = {"drive": 1.2 * r["knobs"].get("drive_fraction", 0.75) / 0.75,
                                         "witness": 0.4}
        (d / f"sample_{r['idx']:05d}.json").write_text(json.dumps(rec))


def _golden_campaign(root, name="old", injector_settings=True, sha=GOLDEN_SHA, n=3):
    d = root / name
    d.mkdir()
    keys, lo, hi, _ = resolve_sweep_set("xtcav23")
    rng = np.random.default_rng(0)
    _write_samples(d, [{"idx": i, "knobs": {k: float(rng.uniform(a, b)) for k, a, b in zip(keys, lo, hi)}}
                       for i in range(n)])
    fixed = {"baseline_settings": dict(LINAC_GOLDEN), "fixed_overrides": dict(FIXED),
             "baseline_config_sha256": "abc", "input_beam_sha256": sha, "csrTF": True,
             "transverseWakes": True, "num_macro_particles": 100000}
    if injector_settings:
        fixed["injector_settings"] = injector_golden()
    camp = {"name": name, "swept": {"sweep_set": "xtcav23", "knob_keys": keys}, "fixed": fixed}
    return d, camp


def _injector_campaign(root, name="inj", grid=64, n=4):
    d = root / name
    d.mkdir()
    keys, lo, hi, _ = resolve_sweep_set("xtcav23_inj12")
    rng = np.random.default_rng(1)
    _write_samples(d, [{"idx": i, "knobs": {k: float(rng.uniform(a, b)) for k, a, b in zip(keys, lo, hi)}}
                       for i in range(n)], q_in=True)
    cfg = {"name": name, "sweep_set": "xtcav23_inj12", "linac_sweep_set": "xtcav23",
           "injector_sweep_set": "inj12", "csrTF": True, "transverseWakes": True,
           "baseline_config": "x.yml", "fixed_overrides": dict(FIXED),
           "injector": {"n_particles": 100000, "grid": grid, "arrival": "absolute"}}
    rec = ic.campaign_record(cfg, dict(LINAC_GOLDEN), {"L0AF_phase:theta0_deg": 359.86},
                             {"code_version": "injector-v1", "cache_key": "k", "mean_t_l0afend_s": 1.4e-8},
                             GOLDEN_SHA)
    rec["fixed"]["baseline_config_sha256"] = "abc"
    return d, rec


def _run(root, subdir, sweep_set, cjs=None, allow_drop=(), transmission="per_sample"):
    out = root / "out.h5"
    preprocess(subdir=subdir, p=16, sweep_set=sweep_set, treaty_point="XTCAVF", out=str(out),
               verbose=False, data_root=root, campaign_jsons=cjs, allow_drop=allow_drop,
               transmission=transmission)
    with h5py.File(out) as h:
        return {k: h[k][...] for k in h}


def test_golden_campaign_embeds_at_injector_golden_via_external_json(tmp_path):
    d_old, camp_old = _golden_campaign(tmp_path)
    d_inj, camp_inj = _injector_campaign(tmp_path)
    # the old campaign's record lives OUTSIDE its data dir (backfill; data/ untouched)
    cj_old = tmp_path / "backfill_old.json"
    cj_old.write_text(json.dumps(camp_old))
    (d_inj / "campaign.json").write_text(json.dumps(camp_inj))
    assert not (d_old / "campaign.json").exists()
    H = _run(tmp_path, "old,inj", "xtcav23_inj12", cjs={"old": str(cj_old)})
    keys = resolve_sweep_set("xtcav23_inj12")[0]
    K, camp = H["knobs"], H["campaign"]
    assert K.shape == (7, 35)
    for k in INJECTOR_KEYS:
        np.testing.assert_allclose(K[camp == 0, keys.index(k)], injector_golden()[k], rtol=1e-6)
    assert np.ptp(K[camp == 1, keys.index("laser_timing_ps")]) > 0
    # injected charges: recorded by the injector campaign, NaN for the old one
    assert np.isnan(H["drive_q_in_nC"][camp == 0]).all() and np.isfinite(H["drive_q_in_nC"][camp == 1]).all()


def test_golden_campaign_without_injector_settings_refused(tmp_path):
    d_old, camp_old = _golden_campaign(tmp_path, injector_settings=False)
    (d_old / "campaign.json").write_text(json.dumps(camp_old))
    with pytest.raises(ValueError, match="no fixed value"):
        _run(tmp_path, "old", "xtcav23_inj12")


def test_injector_merge_checks(tmp_path):
    d_old, camp_old = _golden_campaign(tmp_path, sha="other-beam")
    (d_old / "campaign.json").write_text(json.dumps(camp_old))
    d_inj, camp_inj = _injector_campaign(tmp_path)
    (d_inj / "campaign.json").write_text(json.dumps(camp_inj))
    with pytest.raises(ValueError, match="input beam"):    # golden equivalent != that beam
        _run(tmp_path, "old,inj", "xtcav23_inj12")
    d2, camp2 = _injector_campaign(tmp_path, name="inj32", grid=32)
    (d2 / "campaign.json").write_text(json.dumps(camp2))
    with pytest.raises(ValueError, match="injector grid"):
        _run(tmp_path, "inj,inj32", "xtcav23_inj12")
    d3, camp3 = _injector_campaign(tmp_path, name="inj_b")
    (d3 / "campaign.json").write_text(json.dumps(camp3))
    assert _run(tmp_path, "inj,inj_b", "xtcav23_inj12")["knobs"].shape == (8, 35)


def test_knob_drop_rule_for_injector_knobs(tmp_path):
    d_inj, camp_inj = _injector_campaign(tmp_path)
    (d_inj / "campaign.json").write_text(json.dumps(camp_inj))
    with pytest.raises(ValueError, match="not downstream"):  # 23-knob model can't drop them silently
        _run(tmp_path, "inj", "xtcav23")
    H = _run(tmp_path, "inj", "xtcav23", allow_drop=INJECTOR_KEYS)   # explicit marginalization
    assert H["knobs"].shape == (4, 23)


def test_resume_guard_lock_retry_and_pair_seeds(tmp_path):
    cfg = _cfg(tmp_path)
    out = Path(cfg["output_dir"]); out.mkdir(parents=True)
    ic._check_resume(cfg, out, force=False)                       # first launch records the hash
    ic._check_resume({**cfg, "n_workers": 64}, out, force=False)  # worker count is not data
    with pytest.raises(SystemExit, match="config changed"):
        ic._check_resume({**cfg, "injector": {**cfg["injector"], "grid": 48}}, out, force=False)
    lock = ic._lock(out)
    with pytest.raises(SystemExit, match="already being run"):
        ic._lock(out)
    lock.unlink()
    j = out / "sample_00000.json"
    j.write_text(json.dumps({"success": False, "attempts": 1}))
    assert ic._is_done(j) and not ic._is_done(j, retry_failed=True)
    j.write_text(json.dumps({"success": False, "attempts": ic.MAX_ATTEMPTS}))
    assert ic._is_done(j, retry_failed=True)
    rows = ic.make_rows(cfg)
    for p in (r for r in rows if r["block"] == "paired_golden"):
        nested = next(r for r in rows if r["block"] == "nested" and r["linac_id"] == p["linac_id"])
        assert ic.bmad_seed(cfg, p) == ic.bmad_seed(cfg, nested)          # pair shares radiation draws
        assert p["linac_region"] == nested["linac_region"]
    assert all("linac_region" in r for r in rows)


def test_test_points_pairing_jacobian_and_correlated_l1_energy(tmp_path):
    box = {"L1PhaseSet": [-26.5, -18.5], "L2PhaseSet": [-41.0, -33.0]}
    cfg = _cfg(tmp_path, injector={"golden": True, "lhs": 20, "test_points": 5},
               linac={"shared": {"baseline": True, "lhs": 1, "controller": 2}, "per_injector_lhs": 10,
                      "controller_frac": 0.4, "controller_box": box,
                      "controller_l1_energy": {"k_max": 0.9, "dphi_max_deg": 2.5, "gain_eV": 210e6}},
               pair_golden_frac=0.1, pair_golden_frac_test=0.2,
               jacobian={"n_points": 2, "injector_points": ["golden", "lhs0"],
                         "deltas": {"L1PhaseSet": [-0.5, 0.5], "L2PhaseSet": [0.25]}})
    cfg["linac_sweep_set"], cfg["sweep_set"] = "xtcav23e", "xtcav23e"
    rows = ic.make_rows(cfg)
    test = {r["injector_point"] for r in rows if r["holdout"] and r["block"] == "nested"}
    assert len(test) == 5
    pairs = [r for r in rows if r["block"] == "paired_golden"]
    assert all(r["holdout"] == (r["pair_of"] in test) for r in pairs)
    assert sum(r["holdout"] for r in pairs) == 10                       # 0.2 x 5 points x 10
    ctl = [r["knobs"] for r in rows if r["linac_region"] == "controller" and r["block"] == "nested"]
    assert min(k["L1PhaseSet"] for k in ctl) >= -26.5 and max(k["L2PhaseSet"] for k in ctl) <= -33.0
    assert np.std([k["L1EnergyOffset"] for k in ctl]) > 3 * 0.21e6      # correlated band >> readback jitter
    jac = [r for r in rows if r["block"] == "jacobian"]
    assert len(jac) == 2 * 2 * 4 and len({ic.bmad_seed(cfg, r) for r in jac}) == 2
    keys, lo, hi, _ = ic.resolve_sweep_set("xtcav23e")
    assert all(lo[keys.index("L1PhaseSet")] <= r["knobs"]["L1PhaseSet"] <= hi[keys.index("L1PhaseSet")] for r in jac)


def test_local_injector_stratum(tmp_path):
    dist = {"GUNF:theta0_deg": {"dist": "normal", "width": 0.25},
            "drive_fraction": {"dist": "uniform", "width": 0.06},
            "distgen:start:MTE:value": {"dist": "normal", "width": 10.0}}
    cfg = _cfg(tmp_path, injector={"golden": True, "lhs": 20, "local": {"n": 40, "dist": dist},
                                   "test_points": 6})
    rows = ic.make_rows(cfg)
    keys, lo, hi, _ = resolve_sweep_set("inj12")
    g = injector_golden(keys)
    loc = {r["injector_point"]: r["injector"] for r in rows if r["injector_point"].startswith("lhsloc")}
    assert len(loc) == 40
    nested = [r for r in rows if r["block"] == "nested"]
    assert {r["injector_point"] for r in nested} >= set(loc)          # local points are nested too
    ph = np.array([p["GUNF:theta0_deg"] for p in loc.values()]) - g["GUNF:theta0_deg"]
    assert 0.15 < ph.std() < 0.35 and np.abs(ph).max() <= 0.5 + 1e-9   # N(0, 0.25) clipped to the box
    df = np.array([p["drive_fraction"] for p in loc.values()])
    assert df.min() >= 0.69 - 1e-9 and df.max() <= 0.80 + 1e-9
    for p in loc.values():                                              # undistributed knobs: golden
        assert p["laser_timing_ps"] == g["laser_timing_ps"]
    reg = {r["injector_point"]: r["injector_region"] for r in rows if r["block"] != "paired_golden"}
    assert all(v == "local" for t, v in reg.items() if t.startswith("lhsloc"))
    assert all(v == "full" for t, v in reg.items() if t.startswith("lhs") and not t.startswith("lhsloc"))
    for r in rows:
        if r["block"] == "paired_golden":
            assert r["injector_region"] == ("local" if r["pair_of"].startswith("lhsloc") else "full")
    with pytest.raises(KeyError):
        ic.make_rows(_cfg(tmp_path, injector={"lhs": 2, "local": {"n": 2, "dist": {"nope": {"width": 1}}}}))
    old = ic.make_rows(_cfg(tmp_path))                                  # no local block: no new field
    assert all("injector_region" not in r for r in old)


# ---------------------------------------------------------------- calibration campaigns (conformal/README.md)
# Kept in this file: importing injector_campaign pins OMP/BLAS threads to 1, and a module that sorts before
# test_compat.py would then run the compat goldens single-threaded (they drift past rtol 1e-5).

CAL_CFG = {"linac_sweep_set": "xtcav23e_l0b2", "injector_sweep_set": "inj12",
           "design": {"seed": 7, "calibration": {"n": 200, "sampler": "iid", "stratum": "uniform"}}}


def test_calibration_rows_are_independent_draws_inside_the_box():
    rows = ic.make_rows(CAL_CFG)
    keys, low, high, _ = resolve_sweep_set("xtcav23e_l0b2_inj12")
    x = np.array([[{**r["knobs"], **r["injector"]}[k] for k in keys] for r in rows])
    assert len(rows) == 200 and {r["block"] for r in rows} == {"calibration"}
    assert np.all(x >= low) and np.all(x <= high)
    assert len(ic.injector_points(rows)) == 200                  # one Impact-T beam per row
    assert len({r["linac_id"] for r in rows}) == 200             # one Tao seed per row
    assert ic.make_rows(CAL_CFG) == rows                         # deterministic by seed


def test_calibration_offset_band_and_fixed_knobs():
    band = {f"{s}ERkG": [f"{s}ELkG", 300.0] for s in ("S1", "S2", "S3")}
    cal = {"n": 300, "sampler": "iid", "stratum": "uniform", "offset_from": band, "fixed_knobs": {"Q5FFkG": -72.19}}
    cfg = {"linac_sweep_set": "xtcav25_l0b25", "injector_sweep_set": "inj13f", "design": {"seed": 7, "calibration": cal}}
    rows = ic.make_rows(cfg)
    keys, low, high, _ = resolve_sweep_set("xtcav25_l0b25_inj13f")
    x = np.array([[{**r["knobs"], **r["injector"]}[k] for k in keys] for r in rows])
    assert np.all(x >= low) and np.all(x <= high)
    for right, (left, w) in band.items():
        d = x[:, keys.index(right)] - x[:, keys.index(left)]
        assert np.all(np.abs(d) <= w) and d.min() < -0.8 * w and d.max() > 0.8 * w
    assert all(r["knobs"]["Q5FFkG"] == -72.19 for r in rows)
    plain = ic.make_rows({**cfg, "design": {"seed": 7, "calibration": {"n": 300}}})
    assert [r["injector"] for r in plain] == [r["injector"] for r in rows]   # the band does not move the other draws
    with pytest.raises(ValueError, match="leaves the box"):
        ic.make_rows({**cfg, "design": {"seed": 7, "calibration": {**cal, "offset_from": {"S1ERkG": ["S1ELkG", 400.0]}}}})


def test_calibration_design_takes_no_other_blocks():
    cfg = {**CAL_CFG, "design": {**CAL_CFG["design"], "pair_golden_frac": 0.25}}
    with pytest.raises(ValueError):
        ic.make_rows(cfg)


def _query_cfg(points_path, **q):
    return {"linac_sweep_set": "xtcav25_l0b25", "injector_sweep_set": "inj13f",
            "design": {"seed": 7, "query": {"points": str(points_path), **q}}}


def test_query_rows_from_csv_and_json(tmp_path):
    keys, _, _, base = resolve_sweep_set("xtcav25_l0b25_inj13f")
    lkeys = resolve_sweep_set("xtcav25_l0b25")[0]
    p0, p1 = dict(base), {**base, "L1PhaseSet": -20.0}
    (tmp_path / "p.json").write_text(json.dumps([p0, {**p1, "tag": "a", "linac_id": 5}]))
    with open(tmp_path / "p.csv", "w") as f:
        f.write(",".join(keys + ["tag", "linac_id"]) + "\n")
        f.write(",".join([repr(float(p0[k])) for k in keys] + ["", ""]) + "\n")
        f.write(",".join([repr(float(p1[k])) for k in keys] + ["a", "5"]) + "\n")
    fixed = {"Q5FFkG": -72.19}
    for name in ("p.json", "p.csv"):
        rows = ic.make_rows(_query_cfg(tmp_path / name, fixed_knobs=fixed))
        assert [r["idx"] for r in rows] == [0, 1] and {r["block"] for r in rows} == {"query"}
        assert [r["linac_id"] for r in rows] == [0, 5]                 # default = row index
        assert "query_tag" not in rows[0] and rows[1]["query_tag"] == "a"
        assert rows[1]["knobs"] == {**fixed, **{k: float(p1[k]) for k in lkeys}}
        assert {**rows[1]["knobs"], **rows[1]["injector"]} == {**fixed, **{k: float(p1[k]) for k in keys}}
        assert len(ic.injector_points(rows)) == 1                     # same injector setting -> one beam
        assert not any("outside_box" in r for r in rows)


def test_query_rows_flag_points_outside_the_box_and_band(tmp_path):
    base = resolve_sweep_set("xtcav25_l0b25_inj13f")[3]
    band = {"S1ERkG": ["S1ELkG", 300.0]}
    pts = [{**base, "L0BPhaseSet": -9.0}, {**base, "S1ERkG": base["S1ELkG"] + 400.0}]
    (tmp_path / "p.json").write_text(json.dumps(pts))
    rows = ic.make_rows(_query_cfg(tmp_path / "p.json", band=band))
    assert rows[0]["outside_box"] == {"L0BPhaseSet": -9.0}            # recorded, not refused
    assert rows[1]["outside_box"] == {"S1ERkG": base["S1ELkG"] + 400.0}


def test_query_rows_refuse_unknown_or_missing_knobs(tmp_path):
    base = resolve_sweep_set("xtcav25_l0b25_inj13f")[3]
    for bad in ({**base, "L3PhaseSet": 0.0}, {k: v for k, v in base.items() if k != "drive_fraction"}):
        (tmp_path / "p.json").write_text(json.dumps([bad]))
        with pytest.raises(ValueError, match="query point 0"):
            ic.make_rows(_query_cfg(tmp_path / "p.json"))
    (tmp_path / "p.json").write_text(json.dumps([base]))
    with pytest.raises(ValueError, match="fixed_knobs are swept"):
        ic.make_rows(_query_cfg(tmp_path / "p.json", fixed_knobs={"L1PhaseSet": -20.0}))
    with pytest.raises(ValueError, match="no other blocks"):
        ic.make_rows({**_query_cfg(tmp_path / "p.json"), "design": {"seed": 7, "query": {}, "bridge": True}})


def _cal_campaign(root, name, purpose):
    d = root / name
    d.mkdir()
    (d / "manifest_meta.json").write_text(json.dumps({"config": {"purpose": purpose} if purpose else {}}))
    (d / "sample_00000.json").write_text(json.dumps({"idx": 0, **({"purpose": purpose} if purpose else {})}))


def test_preprocess_refuses_calibration_campaigns_in_training_tables(tmp_path):
    _cal_campaign(tmp_path, "cal", "calibration")
    _cal_campaign(tmp_path, "train", None)
    with pytest.raises(SystemExit, match="never enters a training table"):
        preprocess(subdir="train,cal", data_root=tmp_path, sweep_set="xtcav23e_l0b2_inj12", verbose=False)
    with pytest.raises(SystemExit, match="not a calibration campaign"):
        preprocess(subdir="cal,train", data_root=tmp_path, sweep_set="xtcav23e_l0b2_inj12", verbose=False,
                   calibration=True)
