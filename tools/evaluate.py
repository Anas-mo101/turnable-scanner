"""Compare a reconstruction of a simulated scan (tools/sim_scan.py) with the true part.

    .venv/bin/python tools/evaluate.py scans/sim_a            # uses scans/sim_a/recon/mesh.ply
    .venv/bin/python tools/evaluate.py scans/sim_a --recon scans/sim_a/recon_x
"""
import argparse
import json
import os
import sys

import numpy as np
import open3d as o3d

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "host"))
from sim_scan import test_part  # noqa: E402  (tools/ is on the path when run as a script)


def normalize(v):
    return v / np.linalg.norm(v)


def plane_basis(n):
    ref = np.array([0.0, 1.0, 0.0]) if abs(n[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = normalize(np.cross(n, ref))
    return e1, np.cross(n, e1)


def circle_fit(xy):
    A = np.c_[2 * xy, np.ones(len(xy))]
    b = (xy ** 2).sum(1)
    s = np.linalg.lstsq(A, b, rcond=None)[0]
    return s[:2], np.sqrt(s[2] + s[0] ** 2 + s[1] ** 2)


def evaluate(scan, recon=None, quiet=False):
    recon = recon or os.path.join(scan, "recon")
    meta = json.load(open(os.path.join(scan, "meta.json")))["sim"]
    ax = json.load(open(os.path.join(recon, "axis.json")))
    mesh = o3d.io.read_triangle_mesh(os.path.join(recon, "mesh.ply"))
    n = np.array(ax["n"]); c = np.array(ax["c"])
    e1, _ = plane_basis(n)
    xax = normalize(e1 - (e1 @ n) * n)
    yax = np.cross(n, xax)
    M = np.vstack([xax, yax, n])
    scale = 1.0                                    # mesh is in mm
    v = np.asarray(mesh.vertices)
    p_cam = (v / 1000.0) @ M + c                   # recon mm -> camera metres
    ex, ey, ez = (np.array(b) for b in meta["cam_basis"])
    Rwc = np.stack([ex, ey, ez], axis=1)
    C = np.array(meta["C"])
    pw = ((p_cam - C) @ Rwc) * 1000.0              # camera -> true world (mm), axis at origin
    gt = test_part()
    ox, oy = meta["axis_offset_mm"]
    gt.translate((-ox, -oy, 0))
    mesh.vertices = o3d.utility.Vector3dVector(pw)

    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(gt))
    sel = pw[:, 2] > 1.5                           # ignore the flat base we added
    d = sc.compute_distance(o3d.core.Tensor(pw[sel].astype(np.float32))).numpy()

    sc2 = o3d.t.geometry.RaycastingScene()
    sc2.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    gs = gt.sample_points_uniformly(200000)
    g = np.asarray(gs.points)
    g = g[g[:, 2] > 1.0]
    dc = sc2.compute_distance(o3d.core.Tensor(g.astype(np.float32))).numpy()

    out = {
        "acc_rms": float(np.sqrt(np.mean(d ** 2))), "acc_p95": float(np.percentile(d, 95)),
        "cmp_rms": float(np.sqrt(np.mean(dc ** 2))), "cmp_p95": float(np.percentile(dc, 95)),
        "cmp_gt2": float(100 * np.mean(dc > 2.0)),
    }
    # feature measurements (true: boss 24, fin 2, slot 12, bbox 70 x 44 x 45)
    q = pw
    r = np.hypot(q[:, 0] - 20, q[:, 1])
    m = (q[:, 2] > 28) & (q[:, 2] < 38) & (r > 8) & (r < 16)
    out["boss_d"] = float(2 * circle_fit(q[m][:, :2])[1]) if m.sum() > 30 else float("nan")
    m = (q[:, 0] > -37) & (q[:, 0] < -31) & (np.abs(q[:, 1]) < 15) & (q[:, 2] > 30) & (q[:, 2] < 42)
    xl, xr = q[m][q[m][:, 0] < -34, 0], q[m][q[m][:, 0] >= -34, 0]
    out["fin_t"] = float(np.median(xr) - np.median(xl)) if len(xl) > 5 and len(xr) > 5 else float("nan")
    m = (np.abs(q[:, 0]) < 9) & (np.abs(q[:, 1]) < 10) & (q[:, 2] > 6) & (q[:, 2] < 22)
    xl, xr = q[m][q[m][:, 0] < 0, 0], q[m][q[m][:, 0] >= 0, 0]
    out["slot_w"] = float(np.median(xr) - np.median(xl)) if len(xl) > 5 and len(xr) > 5 else float("nan")
    sel = q[:, 2] > 1.5
    ext = q[sel].max(0) - q[sel].min(0)
    out["bbox"] = [round(float(e), 2) for e in ext]
    out["watertight"] = bool(mesh.is_edge_manifold(False) and mesh.is_vertex_manifold())
    if not quiet:
        print(f"surface error  RMS {out['acc_rms']:.2f} mm  p95 {out['acc_p95']:.2f}  | missing-detail  RMS {out['cmp_rms']:.2f}  p95 {out['cmp_p95']:.2f}  "
              f">2mm {out['cmp_gt2']:.1f}%")
        print(f"boss diameter {out['boss_d']:.2f} (24)   fin thickness {out['fin_t']:.2f} (2)   slot width {out['slot_w']:.2f} (12)   "
              f"bbox {out['bbox']} (70 x 44 x 45)   watertight {out['watertight']}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("scan")
    ap.add_argument("--recon")
    a = ap.parse_args()
    evaluate(a.scan, a.recon)
