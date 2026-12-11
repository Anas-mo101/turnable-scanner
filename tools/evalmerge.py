"""Score scans of the simulated test part against the known geometry: accuracy and coverage.

    .venv/bin/python tools/evalmerge.py scans/simm_lo scans/simm_hi scans/merged_sim [--pocket]

Each argument is a scan folder (recon/mesh_open.stl is used: the scanned surface without guessed fills).
The true part (tools/sim_scan.py test_part) is aligned to each mesh by ICP, then
  accuracy      distance from the mesh to the true part (mean / 95% / worst 1%)
  coverage      share of the true part's surface that has mesh within 0.6 mm, split by the way the surface faces
                (up / down / sides); the bottom 3 mm are left out because every scan cuts them off the platter.
"""
import argparse
import os
import sys

import numpy as np
import open3d as o3d

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "host"))
from sim_scan import test_part                                          # noqa: E402
from merge import register, to_cloud, transformed                       # noqa: E402


def truth_cloud(pocket):
    m = test_part(pocket)
    m.compute_vertex_normals()
    m.compute_triangle_normals()
    # the part is built from overlapping boxes: drop sample points that lie inside another box
    s = m.sample_points_uniformly(400000, use_triangle_normal=True)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(m))
    p = np.asarray(s.points)
    n = np.asarray(s.normals)
    q = o3d.core.Tensor(np.hstack([p + 0.02 * n, n]).astype(np.float32))
    inside = scene.count_intersections(q).numpy() % 2 == 1               # a ray leaving the point crosses the surface an odd number of times when inside
    keep = ~inside
    c = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(p[keep]))
    c.normals = o3d.utility.Vector3dVector(n[keep])
    return c


def evaluate(path, truth, flip_truth=False):
    mp = path if path.endswith(".stl") else os.path.join(path, "recon", "mesh_open.stl")
    mesh = o3d.io.read_triangle_mesh(mp)
    mesh.compute_triangle_normals()
    mc = to_cloud(mesh, 0.3)
    T, _ = register(truth, mc, "any", log=lambda *a: None)
    t = transformed(truth, T)
    tp, tn = np.asarray(t.points), np.asarray(t.normals)
    up = np.array([0.0, 0, 1])
    # accuracy: mesh points to the truth
    d_mt = np.asarray(mc.compute_point_cloud_distance(t))
    # coverage: truth points to the mesh
    d_tm = np.asarray(t.compute_point_cloud_distance(mc))
    z = (np.asarray(truth.points))[:, 2]                                 # height in the part's own (upright) frame
    nz = np.asarray(truth.normals) @ up
    sel = z > 3.0
    out = {"mean": d_mt.mean(), "p95": np.percentile(d_mt, 95), "p99": np.percentile(d_mt, 99),
           "cov": (d_tm[sel] < 0.6).mean()}
    for name, m in (("up", nz > 0.5), ("down", nz < -0.5), ("sides", np.abs(nz) <= 0.5)):
        mm = m & sel
        out["cov_" + name] = (d_tm[mm] < 0.6).mean() if mm.any() else float("nan")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scans", nargs="+")
    ap.add_argument("--pocket", action="store_true")
    a = ap.parse_args()
    truth = truth_cloud(a.pocket)
    print(f"{'scan':<18}{'accuracy mean/95%/99% (mm)':>30}{'coverage':>10}{'up':>7}{'down':>7}{'sides':>7}")
    for s in a.scans:
        r = evaluate(s, truth)
        print(f"{os.path.basename(s.rstrip('/')):<18}{r['mean']:>12.2f} /{r['p95']:>5.2f} /{r['p99']:>5.2f}"
              f"{r['cov'] * 100:>9.1f}%{r['cov_up'] * 100:>6.0f}%{r['cov_down'] * 100:>6.0f}%{r['cov_sides'] * 100:>6.0f}%")


if __name__ == "__main__":
    main()
