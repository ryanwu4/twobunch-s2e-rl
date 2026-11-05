"""Stage F retrain: pooling the 37-knob campaigns into the 39-knob xtcav24f_l0bf_inj13f frame. The old
sigma_t_ps (both laser pulse lengths) feeds both new pulse-length knobs, Q6EkG comes from the old
campaigns' held value, and the union takes the old boxes' bounds into account. Synthetic campaigns
(feasibility-only rows, no beams), as in test_preprocess_merge."""
import json

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")
pytest.importorskip("pmd_beamphysics")
from twobunch_s2e_rl.datagen.sweep_params import resolve_sweep_set  # noqa: E402
from twobunch_s2e_rl.surrogate.preprocess import preprocess  # noqa: E402

NEW, OLD = "xtcav24f_l0bf_inj13f", "xtcav23w2_l0b2_inj12w2"
POOL = f"{NEW}+{OLD}"
D1, D2 = "distgen:t_dist:dists:d1:sigma_t:value", "distgen:t_dist:dists:d2:sigma_t:value"
HELD = {**resolve_sweep_set(OLD)[3], "Q6EkG": -142.271}     # what the old campaigns held fixed


def _campaign(root, name, sweep_set, held, n=3, seed=0):
    d = root / name
    d.mkdir()
    keys, lo, hi, _ = resolve_sweep_set(sweep_set)
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        knobs = {k: float(rng.uniform(a, b)) for k, a, b in zip(keys, lo, hi)}
        rows.append(knobs)
        (d / f"sample_{i:05d}.json").write_text(json.dumps(
            {"idx": i, "knobs": knobs, "success": True, "specs": {"XTCAVF": {}}}))
    camp = {"name": name, "swept": {"sweep_set": sweep_set, "knob_keys": keys},
            "fixed": {"baseline_settings": dict(held), "fixed_overrides": {},
                      "baseline_config_sha256": "abc", "input_beam_sha256": "def",
                      "csrTF": True, "transverseWakes": True, "num_macro_particles": 50000}}
    (d / "campaign.json").write_text(json.dumps(camp))
    return rows


def _run(root, subdir):
    out = root / "out.h5"
    preprocess(subdir=subdir, p=16, sweep_set=POOL, treaty_point="XTCAVF", out=str(out),
               verbose=False, data_root=root)
    with h5py.File(out) as h:
        return h["knobs"][...], h["campaign"][...]


def test_pool_frame():
    keys, lo, hi, base = resolve_sweep_set(POOL)
    assert keys == resolve_sweep_set(NEW)[0] and len(keys) == 39 and "sigma_t_ps" not in keys
    q = keys.index("distgen:total_charge:value")
    assert (lo[q], hi[q]) == (1350.0, 2450.0)                 # the old charge box is wider
    s_lo, s_hi = (resolve_sweep_set(OLD)[i][resolve_sweep_set(OLD)[0].index("sigma_t_ps")] for i in (1, 2))
    for k in (D1, D2):
        j = keys.index(k)
        assert lo[j] <= s_lo and hi[j] >= s_hi
    assert base == resolve_sweep_set(NEW)[3]
    with pytest.raises(ValueError, match="lacks"):            # the newer set adds knobs: refused
        resolve_sweep_set(f"{OLD}+{NEW}")


def test_old_rows_pool_into_new_frame(tmp_path):
    old = _campaign(tmp_path, "old", OLD, HELD)
    gold = _campaign(tmp_path, "gold", "xtcav23", HELD, seed=1)   # golden beam: sigma_t_ps held fixed
    new = _campaign(tmp_path, "new", NEW, {"Q6EkG": -142.271}, seed=2)
    K, camp = _run(tmp_path, "old,gold,new")
    keys = resolve_sweep_set(POOL)[0]
    c = {k: keys.index(k) for k in (D1, D2, "Q6EkG", "L2PhaseSet")}
    assert K.shape == (9, 39)
    np.testing.assert_allclose(K[camp == 0, c[D1]], [r["sigma_t_ps"] for r in old], rtol=1e-6)
    np.testing.assert_allclose(K[camp == 0, c[D2]], [r["sigma_t_ps"] for r in old], rtol=1e-6)
    np.testing.assert_allclose(K[camp == 1, c[D1]], HELD["sigma_t_ps"], rtol=1e-6)
    np.testing.assert_allclose(K[camp == 1, c[D2]], HELD["sigma_t_ps"], rtol=1e-6)
    np.testing.assert_allclose(K[camp < 2, c["Q6EkG"]], -142.271, rtol=1e-6)
    np.testing.assert_allclose(K[camp == 0, c["L2PhaseSet"]], [r["L2PhaseSet"] for r in old], rtol=1e-6)
    for k in (D1, D2, "Q6EkG"):
        np.testing.assert_allclose(K[camp == 2, c[k]], [r[k] for r in new], rtol=1e-6)


def test_missing_held_value_refused(tmp_path):
    _campaign(tmp_path, "old", OLD, {k: v for k, v in HELD.items() if k != "Q6EkG"})
    with pytest.raises(ValueError, match="Q6EkG"):
        _run(tmp_path, "old")
