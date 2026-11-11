"""The one Bmad tracking path (FACET2_S2E / Tao): used by datagen and validation.

Runs in the bmad-qpad-dev env. `setLattice` layers its overrides on FACET2-S2E's defaults.yml (not
on the baseline yml), so every call must pass the FULL merged settings dict
`{**baseline_yml, **fixed_overrides, **knobs}` — `merged_settings` builds it.
"""
from __future__ import annotations

import numpy as np

# getBeamSpecs only knows golden Twiss at these elements; any other name must pass None
_TWISS_POINTS = ("PR10571", "BEGBC20", "MFFF", "PENT")


def merged_settings(baseline: dict, fixed_overrides: dict | None, knobs: dict) -> dict:
    return {**baseline, **(fixed_overrides or {}), **knobs}


def make_tao(qs, s2e_root, baseline: dict, *, csr: bool, wakes: bool, n_particles: int, scratch,
             saved_at=(), n_bin: int | None = None, lsc_range: str | None = None):
    """`saved_at`: extra elements whose beam Tao must keep in RAM so `track` can read them (Tao
    saves every MARKER plus FACET2-S2E's own list; e.g. the BLEN monitors BL11356 / BL14888 are not
    markers). `n_bin`: longitudinal bins of the 1D CSR calculation; None keeps Activate_CSR.tao's 40
    (initializeTao's own n_bin argument only reaches Tao when autoLoadActiveFile=False).
    `lsc_range`: Bmad element range (e.g. "L0AFEND:ENDBC14_2") with 1D slice longitudinal space
    charge on; None keeps Activate_CSR.tao's space_charge_method = off everywhere."""
    # initializeTao down-samples the GOLDEN input beam to numMacroParticles and fails if that beam
    # is smaller (500k for the 2024-10-14 baseline); each row's own beam replaces it before tracking
    from pmd_beamphysics import ParticleGroup
    n_golden = len(ParticleGroup(str(s2e_root) + baseline["inputBeamFilePathSuffix"]).x)
    tao = qs.initializeTao(
        filePath=str(s2e_root), inputBeamFilePathSuffix=baseline["inputBeamFilePathSuffix"],
        csrTF=csr, transverseWakes=wakes, numMacroParticles=min(n_particles, n_golden),
        scratchPath=str(scratch), randomizeFileNames=True)
    if n_bin is not None:
        tao.cmd(f"set space_charge_com n_bin = {int(n_bin)}")
    if lsc_range:
        tao.cmd(f"set ele {lsc_range} space_charge_method = slice")
    if saved_at:
        tao.cmd(f"set beam add_saved_at = {', '.join(saved_at)}")
    return tao


def l2_machine_solve(v_fixed, v_scan, v_pair, phi_m_deg, spec) -> dict:
    """L2 as the machine's L2_PHASE multiknob scans it (E300/E331 DAQs): the LI12-14 sub-boosters
    move together by `delta_deg`, LI11 (11-4..11-8) stays put, and the BC14 energy feedback opens or
    closes the 14-4 / 14-6 pair (psi -/+ theta about the LI14 sub-booster phase psi) to hold the
    energy. v_*: on-crest voltages of the fixed / scanned / pair groups (pair = (14-4, 14-6)) at the
    model's uniform setting phi_m_deg, whose vector sum Z is the operating point at the scan centre.

    spec: theta0_deg (pair half-angle at the centre), phi11_deg (LI11 phase; None = in phase with
    LI12-14 at the centre), delta_deg (this step's multiknob offset). A common gradient scale and
    the centre sub-booster phase are solved so the centre reproduces Z; at delta the pair angle is
    re-solved so Re (the energy gain) stays at Re Z."""
    p4, p6 = v_pair
    Z = (v_fixed + v_scan + p4 + p6) * np.exp(1j * np.deg2rad(phi_m_deg))
    th0 = np.deg2rad(spec["theta0_deg"])
    Q = lambda th: v_scan + p4 * np.exp(-1j * th) + p6 * np.exp(1j * th)
    if spec.get("phi11_deg") is None:
        W = v_fixed + Q(th0)
        scale, phis = abs(Z) / abs(W), np.angle(Z) - np.angle(W)
        phi11 = phis
    else:
        phi11 = np.deg2rad(spec["phi11_deg"])
        F = v_fixed * np.exp(1j * phi11)
        # |Z/scale - F| = |Q(th0)|, positive root in u = 1/scale
        b, q = (Z * np.conj(F)).real, abs(Q(th0))
        u = (b + np.sqrt(b * b - abs(Z) ** 2 * (abs(F) ** 2 - q * q))) / abs(Z) ** 2
        scale = 1.0 / u
        phis = np.angle((Z * u - F) / Q(th0))
    psi = phis + np.deg2rad(spec["delta_deg"])
    fixed = scale * v_fixed * np.exp(1j * phi11)
    # Re[scale e^{i psi} Q(th)] = scale [v_scan cos psi + A cos th + B sin th]
    A, B = (p4 + p6) * np.cos(psi), (p4 - p6) * np.sin(psi)
    c = (Z.real - fixed.real) / scale - v_scan * np.cos(psi)
    R, beta = np.hypot(A, B), np.arctan2(B, A)
    saturated = abs(c) > R
    roots = [beta + s * np.arccos(np.clip(c / R, -1, 1)) for s in (1, -1)]
    th = min(roots, key=lambda r: abs(np.angle(np.exp(1j * (r - th0)))))
    M = fixed + scale * np.exp(1j * psi) * Q(th)
    deg = lambda r: float(np.rad2deg(r))
    return {"scale": float(scale), "phi11_deg": deg(phi11), "psi_deg": deg(psi), "theta_deg": deg(th),
            "phi_eff_deg": deg(np.angle(M)), "energy_ratio": float(M.real / Z.real),
            "amp_ratio": float(abs(M) / abs(Z)), "saturated": bool(saturated)}


def hold_quad_fields(tao) -> dict:
    """Freeze every quad's field at the present energy profile (FIELD_MASTER = T), as on the machine
    between LEMs; by default Bmad holds K1, i.e. re-LEMs whenever the energy changes. Returns
    {element index: K1} for release_quad_fields."""
    f = "-no_slaves -array_out"
    ix = tao.lat_list("Quadrupole::*", "ele.ix_ele", flags=f)
    k1 = tao.lat_list("Quadrupole::*", "ele.K1", flags=f)
    tao.cmd("set ele Quadrupole::* FIELD_MASTER = T")
    return {int(i): float(k) for i, k in zip(ix, k1)}


def release_quad_fields(tao, k1: dict):
    """Undo hold_quad_fields. Toggling FIELD_MASTER back keeps the held field, so K1 is restored
    explicitly (setLattice never rewrites the linac quads)."""
    tao.cmd("set ele Quadrupole::* FIELD_MASTER = F")
    for i, k in k1.items():
        tao.cmd(f"set ele {i} K1 = {k!r}")


def apply_l2_machine(tao, spec) -> tuple[dict, dict | None]:
    """After setLattice (every L2 cavity at the row's L2PhaseSet = the scan centre, uniform gradient
    on the energy target): re-phase and rescale L2 per l2_machine_solve. Returns its solution plus
    the L2 energy gain Tao reports before and after (equal when the solve held the energy), and the
    hold_quad_fields record when spec has "hold_delta_deg" (else None).

    hold_delta_deg: the multiknob offset the machine was LEM'd at. L2 is first set to that offset and
    every quad's field frozen there, then set to this step's offset, so the quads see the energy-
    profile change as a focusing error. The caller must release_quad_fields after tracking."""
    from FACET2_S2E.simulators.bmad.lattice.linac import getLinacMatchStrings
    names = [str(n) for n in getLinacMatchStrings(tao)[1]]
    get = lambda n, a: float(tao.lat_list(n, f"ele.{a}", flags="-no_slaves -array_out")[0])
    V = {n: get(n, "VOLTAGE") for n in names}
    G = {n: get(n, "GRADIENT") for n in names}
    phi0 = {n: get(n, "PHI0") for n in names}
    phi_m = 360.0 * phi0[names[0]]
    assert all(abs(360.0 * p - phi_m) < 1e-9 for p in phi0.values()), "L2 not at one phase"
    group = lambda n: ("fixed" if n.startswith("K11_") else "p4" if n.startswith("K14_4")
                       else "p6" if n.startswith("K14_6") else "scan")
    tot = {g: sum(v for n, v in V.items() if group(n) == g) for g in ("fixed", "scan", "p4", "p6")}
    energy = lambda: sum(get(n, "VOLTAGE") * np.cos(2 * np.pi * get(n, "PHI0")) for n in names)

    def set_l2(delta):
        sol = l2_machine_solve(tot["fixed"], tot["scan"], (tot["p4"], tot["p6"]), phi_m,
                               {**spec, "delta_deg": delta})
        phase = {"fixed": sol["phi11_deg"], "scan": sol["psi_deg"],
                 "p4": sol["psi_deg"] - sol["theta_deg"], "p6": sol["psi_deg"] + sol["theta_deg"]}
        for n in names:
            tao.cmd(f"set ele {n} PHI0 = {phase[group(n)] / 360.0}")
            tao.cmd(f"set ele {n} GRADIENT = {G[n] * sol['scale']}")
        return sol

    e0, held = energy(), None
    if spec.get("hold_delta_deg") is not None:
        set_l2(spec["hold_delta_deg"])
        held = hold_quad_fields(tao)
    sol = set_l2(spec["delta_deg"])
    sol["energy_before_eV"], sol["energy_after_eV"] = e0, energy()
    return sol, held


def l2_split_psi_deg(v11: float, v_rest: float, phi_eq_deg: float) -> float:
    """LI12-14 phase psi [deg] that gives the vector sum v11 + v_rest exp(i psi) the phase phi_eq (LI11 on crest):
    v_rest sin(psi - phi) = v11 sin(phi)."""
    phi = np.deg2rad(phi_eq_deg)
    return float(np.rad2deg(phi + np.arcsin(np.clip(v11 * np.sin(phi) / v_rest, -1.0, 1.0))))


def apply_l2_split(tao, phi_eq_deg: float, energy_target_eV: float) -> dict:
    """Stage F L2 topology (xtcav-gpsr-tuning docs/stageF_proposal.md): LI11 (K11_4..8) on crest, the
    LI12-14 cavities at one phase psi chosen so the vector sum Z = sum V exp(i phi) has phase phi_eq_deg,
    then one gradient scale back onto the energy target (as setLattice). The energy kick after L2 is
    Re[Z exp(ikz)], so rows with the same phi_eq and energy match the single-topology rows at
    L2PhaseSet = phi_eq longitudinally; only the energy profile along L2 differs."""
    from FACET2_S2E.simulators.bmad.lattice.linac import getLinacMatchStrings, setLinacGradientAuto
    names = [str(n) for n in getLinacMatchStrings(tao)[1]]
    volt = {n: float(tao.ele_param(n, "ele.voltage")["ele_voltage"]) for n in names}
    k11 = [n for n in names if n.startswith("K11_")]
    v11, vr = sum(volt[n] for n in k11), sum(v for n, v in volt.items() if n not in k11)
    psi = np.deg2rad(l2_split_psi_deg(v11, vr, phi_eq_deg))
    for n in names:
        tao.cmd(f"set ele {n} PHI0 = {(0.0 if n in k11 else np.rad2deg(psi)) / 360.0}")
    setLinacGradientAuto(tao, names, energy_target_eV)
    v = np.array([float(tao.ele_param(n, "ele.voltage")["ele_voltage"]) for n in names])
    ph = np.array([float(tao.ele_param(n, "ele.phi0")["ele_phi0"]) for n in names]) * 2 * np.pi
    z = np.sum(v * np.exp(1j * ph))
    out = {"psi_deg": float(np.rad2deg(psi)), "phi_eq_deg": float(np.rad2deg(np.angle(z))),
           "energy_gain_eV": float(z.real), "v11_frac": float(v11 / (v11 + vr))}
    if abs(out["phi_eq_deg"] - phi_eq_deg) > 0.05:
        raise RuntimeError(f"L2 split: vector-sum phase {out['phi_eq_deg']:.3f} != {phi_eq_deg:.3f}")
    return out


# Beam-energy feedback (xtcav-gpsr-tuning docs/stageG_energy_reference_plan.md, Ryan 11-09): hold the BEAM at the
# bend energies, as the machine's DL10 / BC11 / BC14 / BC20 energy feedbacks do, instead of the lattice (whose
# reference particle feels no wakes, so the tracked beam ends 1-2 % low). After FACET2-S2E branch
# KirikaUeno/reorganized bca9b04 (edit_energy_based_on_beam_*), but the correction goes into the cavities'
# GRADIENT_ERR, which Bmad leaves out of the reference energy: P0C, every magnet's K and field and the bend geometry
# stay at the design energies and only the beam is moved onto them (the first version raised GRADIENT and held the
# magnet fields: the same beam, but P0C up to 1.4 % above it). Either way the single-particle orbit feels the
# correction but no wakes and ends ~1.4 % high at BC20, where it is lost at the Q1EL aperture; Bmad needs that orbit
# for the ISR maps, so the feedback runs with ISR fluctuations off (track's radiation_fluctuations=False).
# CSR: with L0B, L1 or L2's GRADIENT_ERR non-zero, Bmad's 1-D CSR blows up any beam in BC20's first bend (B1LE: a lone
# 0.47 nC witness goes 57 -> 1016 MeV wide; CSR off, or the same beam re-tracked with GRADIENT_ERR zero, is clean;
# L3's alone is harmless; BC11 / BC14 unaffected). No cavity lies past BEGBC20, so the final pass tracks to
# CAVITY_SPLIT_AT, restores GRADIENT_ERR and tracks on from the saved beam (xtcav-gpsr-tuning stageG log 11-10).
CAVITY_SPLIT_AT = "BEGBC20"
# (section, start, end): the section's cavities are scaled so the beam's mean pz at `end` equals the lattice P0C
# there (the design energy: design_reference puts P0C on 125 / 335 / 4500 / 10000 MeV).
FEEDBACK_SECTIONS = (("L0B", None, "BX0FBEG"), ("L1", "BX0FBEG", "BC11CBEG"),
                     ("L2", "BC11CBEG", "ENDL2F"), ("L3", "ENDL2F", "ENDL3F_2"))
FEEDBACK_POINTS = tuple(e for _, _, e in FEEDBACK_SECTIONS)
ENERGY_OFFSET_KNOBS = ("L0BEnergyOffset", "L1EnergyOffset", "L2EnergyOffset", "L3EnergyOffset")
# Feedback-frame inputs (Ryan 11-10): offsets [eV] of the BEAM's energy setpoint at BC14 / BC20 from the bend energy,
# as a machine energy feedback with a BPM setpoint off zero (E331: BC14 step medians vary 0.1-0.45 % rms). They act
# on the feedback's targets only; the reference and every magnet stay at the design energies.
SETPOINT_OFFSET_KNOBS = {"BC14EnergyOffset": "ENDL2F", "BC20EnergyOffset": "ENDL3F_2"}
FIELD_CHECK = {"Q5FF": "B1_GRADIENT", "Q12201": "B1_GRADIENT", "S2EL": "B2_GRADIENT"}
# Bmad's reference momentum at DL10 that setLattice assumes (its L1 gain target is 0.335e9 - 0.125e9, its DL10 quad
# fields are the official lattice's at 125 MeV) and the machine runs (ops bend energies 125.1 / 335.0 / 10000.2 MeV).
DESIGN_P0C_DL10 = 0.125e9


def design_reference(qs, tao, settings: dict) -> tuple[dict, dict]:
    """Put Bmad's reference on the design energies (Ryan 11-10). setLattice replaces L0B's voltage (59.5 MV +
    L0BEnergyOffset at L0BPhaseSet), and Bmad's reference starts at 64.0 MeV at L0AFEND whatever beam Impact-T
    hands over (68.2 MeV), so with the offset at 0 P0C at BX0FBEG is 121.47 MeV at -15 deg, not the official
    lattice's 125.0; L1 / L2 / L3 are fixed gains, so every later P0C is short by the same MeV. Here: L1 / L2 / L3
    offsets 0 and L0BEnergyOffset solved so that P0C(BX0FBEG) = DESIGN_P0C_DL10 at the row's L0B phase (then 335 /
    4500 / 10000 MeV downstream). This moves L0B's lattice voltage; the cavity feedback then trims the voltage the
    beam sees through GRADIENT_ERR. Returns (settings with the solved offsets, record). Calls setLattice."""
    settings = {**settings, **{k: 0.0 for k in ENERGY_OFFSET_KNOBS}}
    qs.setLattice(tao, **settings)
    p0c = lambda: float(tao.ele_gen_attribs("BX0FBEG")["P0C"])
    rec = {"target_eV": DESIGN_P0C_DL10, "p0c_BX0FBEG_offsets0_eV": p0c()}
    cos = np.cos(np.deg2rad(float(settings["L0BPhaseSet"])))
    for _ in range(4):
        err = DESIGN_P0C_DL10 - p0c()
        if abs(err) < 1.0e3:
            break
        settings["L0BEnergyOffset"] += err / cos
        qs.setLattice(tao, **settings)
    else:
        raise RuntimeError(f"design_reference: P0C(BX0FBEG) {p0c():.6g} eV after 4 steps")
    rec.update({"L0BEnergyOffset_V": settings["L0BEnergyOffset"], "p0c_BX0FBEG_eV": p0c(),
                "L0BF_voltage_V": float(tao.ele_gen_attribs("L0BF")["VOLTAGE"])})
    return settings, rec


def _mean_pz(P) -> float:
    return float(np.average(P.pz, weights=np.asarray(P.weight, float)))


def _scale_section(tao, sec, coef):
    """Scale the section's tracked gradients (GRADIENT + GRADIENT_ERR) by coef through GRADIENT_ERR."""
    from FACET2_S2E.simulators.bmad.lattice.linac import matchStringWrapper
    names = ["L0BF"] if sec == "L0B" else list(map(str, matchStringWrapper(tao, sec)))
    tao.cmd("set global lattice_calc_on = F")
    for n in names:
        a = tao.ele_gen_attribs(n)
        g, err = float(a["GRADIENT"]), float(a["GRADIENT_ERR"])
        tao.cmd(f"set ele {n} GRADIENT_ERR = {(g + err) * coef - g!r}")
    tao.cmd("set global lattice_calc_on = T")


def _feedback_cavities(tao) -> list[str]:
    from FACET2_S2E.simulators.bmad.lattice.linac import matchStringWrapper
    return [n for sec, _, _ in FEEDBACK_SECTIONS
            for n in (["L0BF"] if sec == "L0B" else map(str, matchStringWrapper(tao, sec)))]


def _get_grad_err(tao, names) -> dict:
    return {n: float(tao.ele_gen_attribs(n)["GRADIENT_ERR"]) for n in names}


def _set_grad_err(tao, values: dict):
    tao.cmd("set global lattice_calc_on = F")
    for n, v in values.items():
        tao.cmd(f"set ele {n} GRADIENT_ERR = {v!r}")
    tao.cmd("set global lattice_calc_on = T")


def _field_check(tao) -> dict:
    out = {}
    for n, attr in FIELD_CHECK.items():
        try:
            out[n] = float(tao.ele_gen_attribs(n)[attr])
        except Exception:  # noqa: BLE001
            out[n] = None
    return out


def feedback_targets(tao, offsets: dict | None = None) -> dict:
    """Beam-energy targets [eV] at the feedback points: the lattice P0C there, plus the setpoint offsets
    ({"BC14EnergyOffset": eV, "BC20EnergyOffset": eV}, SETPOINT_OFFSET_KNOBS)."""
    targets = {e: float(tao.ele_gen_attribs(e)["P0C"]) for e in FEEDBACK_POINTS}
    for knob, v in (offsets or {}).items():
        targets[SETPOINT_OFFSET_KNOBS[knob]] += float(v)
    return targets


def beam_energy_feedback(qs, tao, s2e_root, settings: dict, offsets: dict | None = None) -> dict:
    """One-shot sequential feedback (L0B -> BX0FBEG, L1 -> BC11CBEG, L2 -> ENDL2F, L3 -> ENDL3F_2): track from the
    start to the section's end with the corrected upstream sections, then scale the section's voltages by
    1 + (target - pz_end) / (pz_end - pz_start) through GRADIENT_ERR (_scale_section; P0C does not move). The
    residual after the final pass is in the treaty-point specs (FEEDBACK_POINTS must be there, i.e. saved by Tao).
    Call after setLattice / apply_l2_split and before the final trackBeam."""
    from pmd_beamphysics import ParticleGroup
    targets = feedback_targets(tao, offsets)
    before = _field_check(tao)
    start_kw = {k: v for k, v in settings.items() if k == "trackStart"}
    p_in = _mean_pz(ParticleGroup(tao.activeFilePath))
    out = {"targets_eV": targets, "setpoint_offsets_eV": {k: float(v) for k, v in (offsets or {}).items()}, "sections": {}}
    for sec, start, end in FEEDBACK_SECTIONS:
        qs.trackBeam(tao, str(s2e_root), trackEnd=end, **start_kw)
        p_end = _mean_pz(qs.getBeamAtElement(tao, end, tToZ=False))
        p_start = p_in if start is None else _mean_pz(qs.getBeamAtElement(tao, start, tToZ=False))
        coef = 1.0 + (targets[end] - p_end) / (p_end - p_start)
        _scale_section(tao, sec, coef)
        out["sections"][sec] = {"pz_before_eV": p_end, "rel_error_before": (p_end - targets[end]) / targets[end],
                                "scale": coef}
    out["p0c_after_eV"] = {e: float(tao.ele_gen_attribs(e)["P0C"]) for e in FEEDBACK_POINTS}
    out["field_check_before"], out["field_check_after"] = before, _field_check(tao)
    return out


def track(qs, tao, s2e_root, settings: dict, points, *, n_in: int, save_beams_at=(),
          out_prefix=None, laser_heater: dict | None = None, l2_machine: dict | None = None,
          l2_split: bool = False, energy_feedback: str | None = None, random_seed: int | None = None,
          radiation_fluctuations: bool | None = None, split_final_pass: bool = True) -> dict:
    """setLattice + trackBeam with the full merged `settings`, then per treaty point: optionally save
    the beam (`<out_prefix>_<ELE>.h5`), and record live counts + getBeamSpecs. Returns
    {"specs": {ele: {...}}} — the same structure as the campaign sample jsons.

    laser_heater: optional FACET2-S2E addLHmodulation kwargs (laserHeater_laserEnergy [J],
    laserHeater_sigma_t [s], laserHeater_offset [laser sigmas from the beam's mean t]) to turn the
    heater on at HTRUNDF. trackBeam forwards ALL its extra kwargs (here: every lattice setting) to
    addLHmodulation, so the heater call is wrapped to receive only these.

    l2_machine: optional apply_l2_machine spec (machine-like L2 scan step; settings' L2PhaseSet must
    be the scan centre; "hold_delta_deg" freezes the quad fields at that offset). Its solution is
    returned under "l2_machine".

    l2_split: Stage F topology (apply_l2_split): settings' L2PhaseSet is the vector-sum phase phi_eq;
    the solution is returned under "l2_split".

    energy_feedback: None (lattice energies, the campaigns so far), "cavity" (beam_energy_feedback: the beam held
    at the design energies through the cavities' GRADIENT_ERR; leaves Tao changed, so use a fresh Tao per row) or
    "assert" (trackBeam's centerBC14 / centerBC20 + energy asserts at the lattice P0C: at BEGBC14 / BEGBC20 every
    particle's pz is multiplied by P0C / median pz, so the relative spread is kept, and the beam is centred in
    x, px, y, py; FACET2-S2E centerBeam). Both run on the design reference (design_reference: L1 / L2 / L3 energy
    offsets 0, L0B's solved so that P0C is 125 / 335 / 4500 / 10000 MeV; the row's own offsets are ignored).
    The result is returned under "energy_feedback". random_seed: re-set before the final pass ("cavity").

    Settings may carry BC14EnergyOffset / BC20EnergyOffset [eV] (SETPOINT_OFFSET_KNOBS): the beam's energy setpoint
    at BC14 / BC20 relative to the bend energy; they move the feedback's targets, never the lattice.
    split_final_pass: with the "cavity" feedback, stop the final pass at CAVITY_SPLIT_AT, restore GRADIENT_ERR and
    track on (needed on Bmad 20250811, whose 1-D CSR blows the beam up in BC20 otherwise; not needed on 20261023).

    radiation_fluctuations: None (the lattice's bmad_com: ISR fluctuations on) or True / False. The "cavity"
    feedback needs False: Bmad sets up the ISR maps along the single-particle orbit, which feels the feedback's
    gradient correction but no wakes, so it ends ~1.4 % high at BC20 and is lost at the Q1EL aperture (the beam
    itself is on axis). ISR adds ~1e-5 energy spread there."""
    if radiation_fluctuations is not None:
        tao.cmd(f"set bmad_com radiation_fluctuations_on = {'T' if radiation_fluctuations else 'F'}")
    if energy_feedback not in (None, "cavity", "assert"):
        raise ValueError(f"energy_feedback {energy_feedback!r}")
    offsets = {k: float(settings[k]) for k in SETPOINT_OFFSET_KNOBS if k in settings}
    settings = {k: v for k, v in settings.items() if k not in SETPOINT_OFFSET_KNOBS}   # not lattice settings
    if offsets and not energy_feedback and any(offsets.values()):
        raise ValueError("BC14EnergyOffset / BC20EnergyOffset need energy_feedback")
    reference = None
    if energy_feedback:
        settings, reference = design_reference(qs, tao, settings)
    else:
        qs.setLattice(tao, **settings)
    if l2_split and l2_machine:
        raise ValueError("l2_split and l2_machine are exclusive")
    split = (apply_l2_split(tao, float(settings["L2PhaseSet"]),
                            float(settings["L2EnergyOffset"]) + 4.5e9 - 0.335e9) if l2_split else None)
    l2, held = apply_l2_machine(tao, l2_machine) if l2_machine else (None, None)
    efb = None
    split_at = None
    if energy_feedback == "cavity":
        if l2_machine or laser_heater:
            raise ValueError("energy_feedback='cavity' is not combined with l2_machine / laser_heater")
        err0 = _get_grad_err(tao, _feedback_cavities(tao))
        efb = {"mode": "cavity", "reference": reference, **beam_energy_feedback(qs, tao, s2e_root, settings, offsets)}
        split_at = efb["split_at"] = CAVITY_SPLIT_AT if split_final_pass else None
        if random_seed is not None:      # the final pass draws the same radiation numbers as without the feedback
            tao.cmd(f"set global random_seed = {int(random_seed)}")
    elif energy_feedback == "assert":
        e14 = float(tao.ele_gen_attribs("BEGBC14_1")["P0C"]) + offsets.get("BC14EnergyOffset", 0.0)
        e20 = float(tao.ele_gen_attribs("BEGBC20")["P0C"]) + offsets.get("BC20EnergyOffset", 0.0)
        settings = {**settings, "centerBC14": True, "assertBC14Energy": e14, "centerBC20": True,
                    "assertBC20Energy": e20}
        efb = {"mode": "assert", "reference": reference, "assert_eV": {"BEGBC14_1": e14, "BEGBC20": e20}}
    if split_at:
        qs.trackBeam(tao, str(s2e_root), **{**settings, "trackEnd": split_at})
    elif not laser_heater:
        qs.trackBeam(tao, str(s2e_root), **settings)
    else:
        from FACET2_S2E.simulators.bmad import core
        orig = core.addLHmodulation
        core.addLHmodulation = lambda P, **_: orig(P, **laser_heater)
        try:
            qs.trackBeam(tao, str(s2e_root), laserHeater=True, **settings)
        finally:
            core.addLHmodulation = orig
    record = {"specs": {}, **({"l2_machine": l2} if l2 else {}), **({"l2_split": split} if split else {}),
              **({"energy_feedback": efb} if efb else {}),
              **({"radiation_fluctuations": bool(radiation_fluctuations)} if radiation_fluctuations is not None else {})}
    rest = list(points)
    if split_at:  # record the points up to split_at, then track the rest with the feedback's GRADIENT_ERR removed
        s_split = tao.ele_param(split_at, "ele.s")["ele_s"]
        first = [e for e in rest if tao.ele_param(e, "ele.s")["ele_s"] <= s_split]
        for ele in first:
            _record_point(qs, tao, ele, record, save_beams_at, out_prefix, n_in)
        rest = [e for e in rest if e not in first]
        qs.writeBeam(qs.getBeamAtElement(tao, split_at, tToZ=False), tao.patchFilePath)
        _set_grad_err(tao, err0)
        tao.cmd(f"set beam_init position_file={tao.patchFilePath}")
        tao.cmd("reinit beam")
        qs.trackBeam(tao, str(s2e_root), **{**settings, "trackStart": split_at}, autoLoadActiveFile=False)
    for ele in rest:
        _record_point(qs, tao, ele, record, save_beams_at, out_prefix, n_in)
    if held:
        release_quad_fields(tao, held)
    return record


def _record_point(qs, tao, ele, record, save_beams_at, out_prefix, n_in):
    """Live counts + getBeamSpecs of the beam Tao holds at `ele` into record["specs"][ele] (optionally saving it)."""
    try:
        P = qs.getBeamAtElement(tao, ele)
    except ZeroDivisionError:  # no live particle left (getBeamAtElement averages over the weights)
        record["specs"][ele] = {"n_live_total": 0, "transmission_total": 0.0}
        return
    # save before specs: degenerate (fully scraped) beams can crash getBeamSpecs
    if ele in save_beams_at and len(P.x) and out_prefix is not None:
        P.write(f"{out_prefix}_{ele}.h5")
    specs = {"n_live_total": len(P.x), "transmission_total": len(P.x) / n_in}
    if len(P.x):
        # whole-beam moments (a BPM reads the charge-weighted centroid; mean energy = what the
        # energy BPMs / feedbacks see); sigma_z_rms_total is NOT the BLEN signal (coherent
        # radiation ~ form factors of both bunches) -- save beams at the BLEN points for that
        w = np.asarray(P.weight, float)
        specs["sigma_z_rms_total"] = float(np.std(P.z))
        specs["mean_energy_eV"] = float(np.average(P.energy, weights=w))
        specs["mean_x_m"] = float(np.average(P.x, weights=w))
        specs["mean_y_m"] = float(np.average(P.y, weights=w))
        specs["charge_C"] = float(w.sum())
    if len(np.unique(P.weight)) == 2:
        PDrive, PWitness = qs.getDriverAndWitness(P)
        specs["n_live_drive"] = len(PDrive.x)
        specs["n_live_witness"] = len(PWitness.x)
        specs["sigma_z_rms_drive"] = float(np.std(PDrive.z))
        specs["sigma_z_rms_witness"] = float(np.std(PWitness.z))
    try:
        specs.update(qs.getBeamSpecs(P, targetTwiss=ele if ele in _TWISS_POINTS else None) or {})
    except Exception as e:  # noqa: BLE001 - record, don't lose the sample
        specs["specs_error"] = f"{type(e).__name__}: {e}"
    record["specs"][ele] = specs


# (drive, witness) split by per-particle weight: twobunch_cnf.beam_io (identical code)
from twobunch_cnf.beam_io import split_bunches  # noqa: E402,F401


def cloud_metrics(beam_h5) -> dict[str, float]:
    """Truth metrics of a saved two-bunch beam with the SAME kernels the surrogate and reward use
    (`surrogate.properties`), on the full clouds. Needs torch (available in bmad-qpad-dev)."""
    import torch
    from pmd_beamphysics import ParticleGroup
    from ..surrogate import COORD_KEYS
    from ..surrogate.properties import inter_bunch, per_bunch

    drive, witness = split_bunches(ParticleGroup(str(beam_h5)))
    if witness is None:
        return {"witness_lost": 1.0}
    t = lambda pg: torch.tensor(np.stack([getattr(pg, k) for k in COORD_KEYS], 1)[None],
                                dtype=torch.float64)
    d, w = t(drive), t(witness)
    out = {f"drive_{k}": float(v) for k, v in per_bunch(d).items()}
    out.update({f"witness_{k}": float(v) for k, v in per_bunch(w).items()})
    out.update({k: float(v) for k, v in inter_bunch(d, w).items()})
    out["drive_charge_fraction"] = float(drive.charge / (drive.charge + witness.charge))
    out["witness_lost"] = 0.0
    return out

