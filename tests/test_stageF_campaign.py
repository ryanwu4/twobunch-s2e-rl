"""Stage F campaign pieces: the L2 split phase solve, region injector draws, the xtcav24f_l0bf_inj13f box."""
import numpy as np

from twobunch_s2e_rl.datagen.injector_campaign import _region_injector_draws
from twobunch_s2e_rl.datagen.sweep_params import injector_golden, resolve_sweep_set
from twobunch_s2e_rl.sim.bmad import l2_split_psi_deg
from twobunch_s2e_rl.sim.injector import GOLDEN_SETTINGS


def test_l2_split_psi_gives_the_vector_sum_phase():
    for v11, vr, phi in ((0.6, 3.6, -33.4), (0.6, 3.6, -45.0), (1.0, 2.0, -26.0), (0.6, 3.6, 0.0)):
        psi = np.deg2rad(l2_split_psi_deg(v11, vr, phi))
        assert abs(np.rad2deg(np.angle(v11 + vr * np.exp(1j * psi))) - phi) < 1e-9
        assert np.rad2deg(psi) <= phi + 1e-12          # K11 on crest: LI12-14 further off crest


def test_region_draws_stay_in_their_sub_box():
    keys, lo, hi, _ = resolve_sweep_set("inj13f")
    box = {"drive_fraction": [0.68, 0.76], "distgen:total_charge:value": [1500.0, 2250.0]}
    pts = _region_injector_draws(40, box, keys, lo, hi, seed=3)
    assert len(pts) == 40
    for p in pts:
        for k, (a, b) in box.items():
            assert a <= p[k] <= b
        for k, a, b in zip(keys, lo, hi):
            assert a <= p[k] <= b


def test_stagef_box_and_golden():
    keys, lo, hi, base = resolve_sweep_set("xtcav24f_l0bf_inj13f")
    assert len(keys) == 39 and "Q6EkG" in keys and "sigma_t_ps" not in keys
    for k, a, b in zip(keys, lo, hi):
        assert a < b and a <= base[k] <= b, k
    ik = resolve_sweep_set("inj13f")[0]
    g = injector_golden(ik)
    assert all(abs(g[k] - GOLDEN_SETTINGS[k]) < 1e-12 for k in g if k in GOLDEN_SETTINGS)


def test_xtcav25_box_is_the_energy_feedback_frame():
    keys, lo, hi, base = resolve_sweep_set("xtcav25_l0b25_inj13f")
    assert len(keys) == 21 + 1 + 13 and not any("EnergyOffset" in k and k[0] == "L" for k in keys)
    b = dict(zip(keys, zip(lo, hi)))
    assert b["BC14EnergyOffset"] == (-22.5e6, 22.5e6) and b["BC20EnergyOffset"] == (-30.0e6, 30.0e6)
    assert base["L1PhaseSet"] == -21.5 and base["L2PhaseSet"] == -39.0 and base["L0BPhaseSet"] == -13.0
    assert all(b[k] == (-0.002, 0.002) and base[k] == 0.0 for k in keys if k.endswith("Offset") and k.startswith("S"))
    assert all(l < base[k] < h for k, l, h in zip(keys, lo, hi))
