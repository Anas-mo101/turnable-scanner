"""Make cad/refpart.stl, the printed reference part that `scan verify` compares scans against.

Only needed to change the part; the STL is committed. Needs one extra package:
    pip install manifold3d && python tools/make_refpart.py

Millimetres, Z up, standing on z=0, centred on the origin in X and Y. Keep host/refcheck.py's DIMENSIONS in step.
Prints upright without supports (the underside pocket is a 25 mm bridge).
"""
import os

import manifold3d as mf
import numpy as np


def box(x0, x1, y0, y1, z0, z1):
    return mf.Manifold.cube((x1 - x0, y1 - y0, z1 - z0)).translate((x0, y0, z0))


def cyl(cx, cy, r, z0, z1):
    return mf.Manifold.cylinder(z1 - z0, r, r, 256).translate((cx, cy, z0))


part = box(-40, 40, -27.5, 27.5, 0, 16)                          # base
part += box(-40, -15, -27.5, 27.5, 16, 40)                       # tower
part += box(-15, 0, -27.5, 27.5, 16, 28)                         # step
part += cyl(28, 12, 9, 16, 30)                                   # boss, diameter 18
part -= cyl(15, -10, 9, 10, 17)                                  # bore, diameter 18, 6 deep
part -= box(-41, -15, 2.5, 14.5, 26, 41)                         # slot through the tower, 12 wide, 14 deep
part -= box(-32, 0, -16, 9, -1, 8)                               # underside pocket, 8 deep
chamfer = mf.CrossSection([[(28, -28.5), (41, -28.5), (41, -15.5)]]).extrude(18).translate((0, 0, -1))
part -= chamfer                                                  # one cut corner: no two poses look alike

mesh = part.to_mesh()
v = np.asarray(mesh.vert_properties, dtype=np.float32)[:, :3]
f = np.asarray(mesh.tri_verts)
n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
rec = np.zeros(len(f), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
rec["n"], rec["v"] = n, v[f]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cad", "refpart.stl")
with open(out, "wb") as fh:
    fh.write(b"turntable-scanner reference part".ljust(80, b" "))
    fh.write(np.uint32(len(f)).tobytes())
    fh.write(rec.tobytes())
print("wrote", os.path.normpath(out), len(f), "triangles,", round(part.volume() / 1000, 1), "cm3")
