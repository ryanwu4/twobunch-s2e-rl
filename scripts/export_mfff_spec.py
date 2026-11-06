"""Export the MFFF -> XTCAVF segment spec (the stretch between the BC20 exit and the TCAV: Q5FF, Q4FF, Q3FF, the FF
correctors XC1FF / YC1FF / YC2FF / XC3FF, monitors and drifts) at the golden two-bunch baseline, plus the linear maps
from the campaign knobs (kG / kG.m, EPICS-style) to the element attributes the spec carries (quad k1 [1/m^2], kicker
kick [rad]), read back from Tao after setLattice at two settings. Runs under bmad-qpad-dev.

  PYTHONPATH=src python scripts/export_mfff_spec.py -> configs/segment/segment_mfff_xtcavf.json
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import FACET2_S2E as qs

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from xtcav_segment.segment import extract_segment_spec, save_spec, spec_path  # noqa: E402

ROOT = "/home/rwu4/photoinjector-rl/FACET2-S2E"
BASELINE = "setLattice_configs/2024-10-14_twoBunch_baseline.yml"
QUADS = {"Q5FFkG": "Q5FF", "Q4FFkG": "Q4FF", "Q3FFkG": "Q3FF"}
KICKERS = {"XC1FFkG": "XC1FF", "YC1FFkG": "YC1FF", "YC2FFkG": "YC2FF", "XC3FFkG": "XC3FF"}


def main():
    base = qs.loadConfig("/" + BASELINE, ROOT)
    tao = qs.initializeTao(filePath=ROOT, inputBeamFilePathSuffix=base["inputBeamFilePathSuffix"], csrTF=False,
                           numMacroParticles=1e3, scratchPath=tempfile.mkdtemp(), randomizeFileNames=True)
    qs.setLattice(tao, **base)
    spec = extract_segment_spec(tao, start="MFFF", end="XTCAVF", meta={"baseline": BASELINE})
    maps = {}
    for knobs, attr in ((QUADS, "K1"), (KICKERS, "KICK")):
        for key, ele in knobs.items():
            v0 = float(base[key])
            v1 = v0 + (10.0 if attr == "K1" else 0.01)
            out = []
            for v in (v0, v1):
                qs.setLattice(tao, **{**base, key: v})
                out.append(float(tao.ele_gen_attribs(ele)[attr]))
            slope = (out[1] - out[0]) / (v1 - v0)
            maps[key] = {"element": ele, "attr": attr.lower(), "slope": slope, "offset": out[0] - slope * v0,
                         "golden_kG": v0, "golden_attr": out[0]}
    qs.setLattice(tao, **base)
    spec["meta"]["knob_maps"] = maps
    spec["meta"]["tdc_length_m"] = float([e for e in spec["elements"] if e["name"] == "XTCAVF"][0]["attrs"]["l"])
    p = spec_path("mfff_xtcavf")
    save_spec(spec, p)
    print(f"-> {p}: {len(spec['elements'])} elements, s {spec['meta']['start_s_m']:.3f} -> {spec['meta']['end_s_m']:.3f} m")
    for e in spec["elements"]:
        print(f"  {e['name']:10s} {e['key']:12s} L {float(e['attrs'].get('l', 0.0)):.4f}")
    for k, m in maps.items():
        print(f"  {k:8s} -> {m['element']}.{m['attr']} = {m['slope']:+.6e} * kG + {m['offset']:+.3e} (golden {m['golden_kG']:+.5g} -> {m['golden_attr']:+.5e})")


if __name__ == "__main__":
    main()
