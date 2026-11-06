"""The MFFF -> XTCAVF stretch as differentiable optics (Stage G, Ryan 11-05).

Between the BC20 exit (MFFF, 979.0 m) and the TCAV (XTCAVF, 987.1 m) there are only Q5FF, Q4FF, Q3FF, four thin
final-focus correctors (XC1FF, YC1FF, YC2FF, XC3FF), monitors and drifts. Moving the surrogate's output plane from
XTCAVF to MFFF puts these seven knobs into the segment, exactly and at any setting, instead of in the surrogate's
training box.

``ff_segment(spec, knobs, direction)`` builds the stretch for a batch of knob settings (kG / kG.m, the campaign's
EPICS-style values), mapped linearly to element attributes by the spec's ``knob_maps`` (read back from Tao by
scripts/export_mfff_spec.py). direction +1 tracks MFFF -> XTCAVF exit, with the unpowered TCAV as a drift (the
campaign's convention for saved XTCAVF beams). direction -1 is the exact inverse: the elements in reverse order with
negated lengths and kicks (drift-kick-drift tracking is time-reversible). It re-references saved XTCAVF beams to
MFFF.
"""

from __future__ import annotations

import torch

FF_KNOBS = ("Q5FFkG", "Q4FFkG", "Q3FFkG", "XC1FFkG", "YC1FFkG", "YC2FFkG", "XC3FFkG")


def ff_segment(spec: dict, knobs: dict, direction: int = 1, device=None, dtype=torch.float64):
    """cheetah.Segment for the MFFF -> XTCAVF stretch; knobs: {FF_KNOBS key: tensor (B,) or float}."""
    import cheetah

    assert direction in (1, -1)
    fk = {"device": device, "dtype": dtype}
    maps = {m["element"]: (k, m) for k, m in spec["meta"]["knob_maps"].items()}
    assert set(k for k, _ in maps.values()) == set(FF_KNOBS), maps.keys()
    eds = spec["elements"] if direction > 0 else list(reversed(spec["elements"]))
    out = []
    for ed in eds:
        key, name, a = ed["key"].lower(), ed["name"], ed["attrs"]
        L = torch.tensor(direction * float(a.get("l", 0.0)), **fk)
        if name in maps:
            k, m = maps[name]
            v = torch.as_tensor(knobs[k], **fk) * m["slope"] + m["offset"]
            if key == "quadrupole":
                assert not float(a.get("tilt", 0.0)), name
                e = cheetah.Quadrupole(length=L, k1=v, name=name, **fk)
            elif key in ("hkicker", "vkicker"):
                assert not float(a.get("l", 0.0)), f"{name}: thick corrector"
                cls = cheetah.HorizontalCorrector if key == "hkicker" else cheetah.VerticalCorrector
                e = cls(length=L, angle=direction * v, name=name, **fk)
            else:
                raise ValueError(f"{name}: knob-mapped element of type {key}")
        elif key in ("marker", "beginning_ele") or (key in ("monitor", "instrument") and not float(a.get("l", 0.0))):
            continue
        elif key in ("drift", "monitor", "instrument", "pipe", "crab_cavity"):
            e = cheetah.Drift(length=L, name=name, **fk)            # crab_cavity: the unpowered TCAV
        else:
            raise ValueError(f"{name}: unexpected element type {key} between MFFF and XTCAVF")
        if "drift_kick_drift" in type(e).supported_tracking_methods:
            e.tracking_method = "drift_kick_drift"
        out.append(e)
    return cheetah.Segment(elements=out, name="MFFF_to_XTCAVF" if direction > 0 else "XTCAVF_to_MFFF")
