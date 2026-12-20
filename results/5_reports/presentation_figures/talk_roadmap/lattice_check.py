"""Floor geometry of the FACET-II lattice behind beamline.py (run in the Bmad env).

    FACET2_LATTICE=/home/rwu4/photoinjector-rl/FACET2-S2E \
      ~/miniconda3/envs/bmad-qpad-20261023-clean/bin/python lattice_check.py

Prints s and floor x of the section markers and bends, and the chicane excursions the schematic encodes. Tao writes a
digested lattice cache next to the lattice file; the script removes any cache file it created.
"""
import os
from pathlib import Path

import numpy as np
from pytao import Tao

MODEL = Path(os.environ["FACET2_LATTICE"]) / "bmad/models/f2_elec"
MARKERS = ("BEGINJ", "ENDINJ", "BEGDL10", "BEGL1F", "BEGBC11_1", "BEGL2F", "BEGBC14_1", "BEGL3F_1", "BEGBC20",
           "B1LE", "B2LE", "S1EL", "S2EL", "S3EL_1", "B3LE", "Q6E", "B3RE", "S3ER_1", "S2ER", "S1ER", "B2RE", "B1RE",
           "ENDBC20", "MFFF", "XTCAVF", "PENT", "B5D36", "DTOTR")

before = set(MODEL.glob("*.digested*"))
try:
    tao = Tao(f"-init {MODEL}/tao.init -noplot")
    name = [n.upper().split("#")[0] for n in tao.lat_list("*", "ele.name")]
    s = np.array(tao.lat_list("*", "ele.s"))
    x = np.array(tao.lat_list("*", "orbit.floor.x"))
    y = np.array(tao.lat_list("*", "orbit.floor.y"))
finally:
    for f in set(MODEL.glob("*.digested*")) - before:
        f.unlink()

axis = x[name.index("BEGL1F")]
for m in MARKERS:
    i = name.index(m)
    print(f"{m:10s} s = {s[i]:8.2f} m   x - linac axis = {1e3 * (x[i] - axis):8.1f} mm   y = {1e3 * y[i]:6.1f} mm")


def excursion(a, b):
    i, j = name.index(a), name.index(b)
    seg = x[i:j + 1] - axis
    return 1e3 * seg[np.argmax(np.abs(seg))]


print(f"BC11 peak {excursion('BEGBC11_1', 'BEGL2F'):+.0f} mm, BC14 peak {excursion('BEGBC14_1', 'BEGL3F_1'):+.0f} mm, "
      f"BC20 peak {excursion('BEGBC20', 'ENDBC20'):+.0f} mm, BC20 centre (Q6E) {1e3 * (x[name.index('Q6E')] - axis):+.0f} mm")
print(f"L2 length {s[name.index('BEGBC14_1')] - s[name.index('BEGL2F')]:.0f} m, "
      f"L3 length {s[name.index('BEGBC20')] - s[name.index('BEGL3F_1')]:.0f} m")
