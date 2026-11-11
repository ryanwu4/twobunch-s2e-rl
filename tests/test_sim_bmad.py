"""sim.bmad.track against a fake FACET2_S2E module (no Bmad needed)."""
import numpy as np

from twobunch_s2e_rl.sim.bmad import merged_settings, split_bunches, track


class _P:
    def __init__(self, n, weights, z=None):
        self.x = np.zeros(n)
        self.y = np.zeros(n)
        self.energy = np.full(n, 1e10)
        self.z = np.linspace(0.0, 1e-4, n) if z is None else z
        self.weight = np.asarray(weights, float)
        self.written = []

    def __getitem__(self, m):
        return _P(int(m.sum()), self.weight[m], self.z[m])

    def write(self, path):
        self.written.append(path)


class _QS:
    def __init__(self):
        self.calls = []
        self.beams = {"XTCAVF": _P(4, [1.001, 1.001, 0.999, 0.999]), "PENT": _P(0, [])}

    def setLattice(self, tao, **kw):
        self.calls.append(("setLattice", kw))

    def trackBeam(self, tao, root, **kw):
        self.calls.append(("trackBeam", kw))

    def getBeamAtElement(self, tao, ele):
        return self.beams[ele]

    def getDriverAndWitness(self, P):
        return split_bunches(P)

    def getBeamSpecs(self, P, targetTwiss=None):
        if not len(P.x):
            raise ValueError("empty beam")
        return {"twiss": targetTwiss}


def test_merged_settings_order():
    assert merged_settings({"a": 1, "b": 1}, {"b": 2, "c": 2}, {"c": 3}) == {"a": 1, "b": 2, "c": 3}


def test_track_passes_full_settings_and_collects_specs():
    qs, s = _QS(), {"L1PhaseSet": -20.0, "trackEnd": "PENT"}
    rec = track(qs, None, "/root", s, ["XTCAVF", "PENT"], n_in=4, save_beams_at=("XTCAVF", "PENT"),
                out_prefix="/tmp/sample_00007")
    assert qs.calls == [("setLattice", s), ("trackBeam", s)]
    x = rec["specs"]["XTCAVF"]
    assert x["n_live_drive"] == 2 and x["n_live_witness"] == 2 and x["twiss"] is None
    assert {"sigma_z_rms_total", "sigma_z_rms_drive", "sigma_z_rms_witness"} <= set(x)
    assert qs.beams["XTCAVF"].written == ["/tmp/sample_00007_XTCAVF.h5"]
    p = rec["specs"]["PENT"]                       # fully scraped: no beam file, error recorded
    assert p["n_live_total"] == 0 and "specs_error" in p and qs.beams["PENT"].written == []


def test_split_bunches_drive_is_higher_weight():
    d, w = split_bunches(_P(3, [1.001, 0.999, 1.001]))
    assert len(d.x) == 2 and len(w.x) == 1
    d, w = split_bunches(_P(2, [1.0, 1.0]))
    assert w is None


def test_l2_machine_solve_holds_energy_and_reproduces_the_centre():
    from twobunch_s2e_rl.sim.bmad import l2_machine_solve
    v = (1.0e9, 3.0e9, (0.2e9, 0.2e9))
    for phi11 in (None, 0.0):
        spec = {"theta0_deg": 88.0, "phi11_deg": phi11}
        c = l2_machine_solve(*v, -33.9, {**spec, "delta_deg": 0.0})
        assert abs(c["phi_eff_deg"] + 33.9) < 1e-9 and abs(c["amp_ratio"] - 1) < 1e-12
        for d in (-4.0, 4.0):
            s = l2_machine_solve(*v, -33.9, {**spec, "delta_deg": d})
            assert not s["saturated"] and abs(s["energy_ratio"] - 1) < 1e-12
            assert np.sign(s["phi_eff_deg"] + 33.9) == np.sign(d)     # vector sum moves with the knob


def test_design_reference_solves_the_l0b_offset_for_the_row_phase():
    """A fake lattice: P0C(BX0FBEG) = 64 MeV + (59.5 MV + L0BEnergyOffset) cos(L0B phase), as setLattice's L0B."""
    from twobunch_s2e_rl.sim.bmad import DESIGN_P0C_DL10, design_reference

    class Tao:
        s = {}

        def ele_gen_attribs(self, ele):
            v = 59.5e6 + self.s["L0BEnergyOffset"]
            return {"P0C": 64.0e6 + v * np.cos(np.deg2rad(self.s["L0BPhaseSet"])), "VOLTAGE": v}

    class QS:
        n = 0

        def setLattice(self, tao, **kw):
            tao.s, self.n = dict(kw), self.n + 1

    for phase in (-15.0, -10.0, -17.0):
        tao, qs = Tao(), QS()
        row = {"L0BPhaseSet": phase, "L0BEnergyOffset": -2.26e6, "L1EnergyOffset": 1e6, "L2EnergyOffset": -6.8e6,
               "L3EnergyOffset": 11.7e6, "L1PhaseSet": -20.0}
        s, rec = design_reference(qs, tao, row)
        assert abs(rec["p0c_BX0FBEG_eV"] - DESIGN_P0C_DL10) < 1e3 and qs.n == 2
        assert s["L1EnergyOffset"] == s["L2EnergyOffset"] == s["L3EnergyOffset"] == 0.0 and s["L1PhaseSet"] == -20.0
        assert abs(s["L0BEnergyOffset"] - (61.0e6 / np.cos(np.deg2rad(phase)) - 59.5e6)) < 2e3
        assert row["L0BEnergyOffset"] == -2.26e6                     # the caller's row is not modified
    assert abs(rec["p0c_BX0FBEG_offsets0_eV"] - (64.0e6 + 59.5e6 * np.cos(np.deg2rad(-17.0)))) < 1.0


def test_feedback_targets_add_the_setpoint_offsets():
    from twobunch_s2e_rl.sim.bmad import FEEDBACK_POINTS, feedback_targets

    class Tao:
        P = dict(zip(FEEDBACK_POINTS, (125e6, 335e6, 4.5e9, 10e9)))

        def ele_gen_attribs(self, ele):
            return {"P0C": self.P[ele]}

    assert feedback_targets(Tao()) == Tao.P
    t = feedback_targets(Tao(), {"BC14EnergyOffset": -22.5e6, "BC20EnergyOffset": 30e6})
    assert t["ENDL2F"] == 4.5e9 - 22.5e6 and t["ENDL3F_2"] == 10e9 + 30e6
    assert t["BX0FBEG"] == 125e6 and t["BC11CBEG"] == 335e6


def test_track_strips_the_setpoint_offsets_from_the_lattice_settings():
    qs, s = _QS(), {"L1PhaseSet": -20.0, "trackEnd": "PENT", "BC14EnergyOffset": 0.0, "BC20EnergyOffset": 0.0}
    track(qs, None, "/root", s, ["XTCAVF"], n_in=4)
    assert qs.calls == [("setLattice", {"L1PhaseSet": -20.0, "trackEnd": "PENT"}), ("trackBeam", {"L1PhaseSet": -20.0, "trackEnd": "PENT"})]
    try:
        track(qs, None, "/root", {**s, "BC14EnergyOffset": 1e6}, ["XTCAVF"], n_in=4)
        raise AssertionError("an offset without the feedback must be refused")
    except ValueError:
        pass
