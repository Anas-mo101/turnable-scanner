"""Measure a scanned mesh: overall size and the dimensions of its flat and round features.

    .venv/bin/python host/measure.py scans/mug/recon/mesh_open.stl

Use mesh_open.stl (the scanned surface, before closing).  The mesh is in millimetres, Z up, platter at z = 0.

Why fit instead of picking points: a single mesh vertex is only good to about +-0.3 mm, but a plane or cylinder
fitted to thousands of vertices averages that noise away, so a hole diameter or a wall-to-wall distance measured
this way is much better than clicking two vertices.  What fitting cannot remove is a SCALE error (see the
calibration notes in the README).

Output:
  * bounding box (axis aligned and minimal oriented), surface area, volume if the mesh is closed
  * planes   : normal, area, RMS residual
  * cylinders: diameter, axis direction, length, RMS residual
  * distances between parallel planes (wall thickness, slot width, block height ...)
"""
import argparse

import numpy as np
import open3d as o3d


def sample(mesh, spacing=0.4):
    n = int(min(600000, max(20000, mesh.get_surface_area() / spacing ** 2)))
    s = mesh.sample_points_uniformly(n, use_triangle_normal=True)
    return np.asarray(s.points), np.asarray(s.normals)


def fit_plane_ls(p):
    c = p.mean(0)
    u, s, vt = np.linalg.svd(p - c, full_matrices=False)
    n = vt[2]
    return n, c, float(np.sqrt(np.mean(((p - c) @ n) ** 2)))


def circle_fit(xy):
    A = np.c_[2 * xy, np.ones(len(xy))]
    sol = np.linalg.lstsq(A, (xy ** 2).sum(1), rcond=None)[0]
    return sol[:2], float(np.sqrt(max(sol[2] + sol[0] ** 2 + sol[1] ** 2, 0)))


def find_planes(pts, nrm, thresh=0.35, min_pts=600, max_planes=12, ang=12.0):
    planes, rest = [], np.arange(len(pts))
    cosang = np.cos(np.radians(ang))
    for _ in range(max_planes):
        if len(rest) < min_pts:
            break
        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts[rest]))
        model, inl = pcd.segment_plane(thresh, 3, 1500)
        n0 = np.array(model[:3]) / np.linalg.norm(model[:3])
        inl = np.asarray(inl)
        ok = np.abs(nrm[rest[inl]] @ n0) > cosang                    # surface orientation must agree with the plane
        sel = rest[inl][ok]
        if len(sel) < min_pts:
            break
        for _ in range(2):                                           # refit on the inliers, then re-collect
            n, c, rms = fit_plane_ls(pts[sel])
            d = np.abs((pts[rest] - c) @ n)
            sel = rest[(d < thresh) & (np.abs(nrm[rest] @ n) > cosang)]
        n, c, rms = fit_plane_ls(pts[sel])
        planes.append({"n": n, "c": c, "idx": sel, "rms": rms})
        rest = np.setdiff1d(rest, sel)
    return planes, rest


def radial_normals(nrm, q, c2, e1, e2, radial, cos_min=0.9):
    """True where the surface normal points along the radius (towards or away from the axis): a real cylinder."""
    rd = ((q[:, 0] - c2[0])[:, None] * e1 + (q[:, 1] - c2[1])[:, None] * e2) / np.maximum(radial, 1e-9)[:, None]
    return np.abs(np.sum(nrm * rd, axis=1)) > cos_min


def find_cylinders(pts, nrm, idx, rng, thresh=0.5, min_pts=500, max_cyl=6, r_range=(2.0, 300.0)):
    cyl = []
    idx = idx.copy()
    for _ in range(max_cyl):
        if len(idx) < min_pts:
            break
        best = None
        for _ in range(1500):
            i, j = rng.choice(len(idx), 2, replace=False)
            a = np.cross(nrm[idx[i]], nrm[idx[j]])
            if np.linalg.norm(a) < 0.3:
                continue
            a /= np.linalg.norm(a)
            # radius from point 1: points on a cylinder satisfy  (p - c) perpendicular to the axis, c = p - r n
            # use the first normal pair to get the axis point by intersecting the two normal lines in the plane perpendicular to a
            e1 = np.cross(a, [1, 0, 0]) if abs(a[0]) < 0.9 else np.cross(a, [0, 1, 0])
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(a, e1)
            p1, p2 = pts[idx[i]], pts[idx[j]]
            n1 = np.array([nrm[idx[i]] @ e1, nrm[idx[i]] @ e2])
            n2 = np.array([nrm[idx[j]] @ e1, nrm[idx[j]] @ e2])
            q1 = np.array([p1 @ e1, p1 @ e2])
            q2 = np.array([p2 @ e1, p2 @ e2])
            M = np.array([n1, -n2]).T
            if abs(np.linalg.det(M)) < 0.1:
                continue
            t = np.linalg.solve(M, q2 - q1)
            c2 = q1 + t[0] * n1
            r = abs(t[0])
            if not (r_range[0] < r < r_range[1]):
                continue
            q = np.c_[pts[idx] @ e1, pts[idx] @ e2]
            radial = np.linalg.norm(q - c2, axis=1)
            ok = (np.abs(radial - r) < thresh) & (np.abs(nrm[idx] @ a) < 0.2) & radial_normals(nrm[idx], q, c2, e1, e2, radial)
            if best is None or ok.sum() > best[0].sum():
                best = (ok, a, e1, e2, c2)
        if best is None or best[0].sum() < min_pts:
            break
        ok, a, e1, e2, c2 = best
        for _ in range(3):                                           # least-squares refinement
            if ok.sum() < max(10, min_pts // 2):                     # the candidate fell apart: dropped below
                break
            sel = idx[ok]
            # re-estimate axis as the direction of least variance of the normals, then the circle
            u, s, vt = np.linalg.svd(nrm[sel] - nrm[sel].mean(0), full_matrices=False)
            a = vt[2] / np.linalg.norm(vt[2])
            e1 = np.cross(a, [1, 0, 0]) if abs(a[0]) < 0.9 else np.cross(a, [0, 1, 0])
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(a, e1)
            q = np.c_[pts[idx] @ e1, pts[idx] @ e2]
            c2, r = circle_fit(q[ok])
            radial = np.linalg.norm(q - c2, axis=1)
            ok = (np.abs(radial - r) < thresh) & (np.abs(nrm[idx] @ a) < 0.2) & radial_normals(nrm[idx], q, c2, e1, e2, radial)
        sel = idx[ok]
        if len(sel) < min_pts:
            break
        axial = pts[sel] @ a
        cen = c2[0] * e1 + c2[1] * e2
        cyl.append({"r": r, "a": a, "c": cen, "len": float(axial.max() - axial.min()), "n": len(sel),
                    "rms": float(np.sqrt(np.mean((radial[ok] - r) ** 2))),
                    "arc": float(10 * len(np.unique((np.degrees(np.arctan2(pts[sel] @ e2 - c2[1], pts[sel] @ e1 - c2[0])) // 10).astype(int))))})
        idx = np.setdiff1d(idx, sel)
    return cyl


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mesh")
    ap.add_argument("--min-points", type=int, default=600, help="smallest feature (in surface samples, ~0.4 mm apart) to report")
    ap.add_argument("--plane-tol", type=float, default=0.35, help="plane inlier distance, mm")
    args = ap.parse_args()

    mesh = o3d.io.read_triangle_mesh(args.mesh)
    mesh.compute_triangle_normals()
    v = np.asarray(mesh.vertices)
    lo, hi = v.min(0), v.max(0)
    print(f"{args.mesh}: {len(v)} vertices, {len(mesh.triangles)} triangles")
    print(f"bounding box  x {hi[0] - lo[0]:.2f}  y {hi[1] - lo[1]:.2f}  z {hi[2] - lo[2]:.2f} mm  (z from {lo[2]:.2f} to {hi[2]:.2f})")
    obb = mesh.get_oriented_bounding_box()
    print(f"oriented box  {' x '.join(f'{e:.2f}' for e in sorted(obb.extent, reverse=True))} mm")
    print(f"surface area  {mesh.get_surface_area() / 100:.1f} cm^2", end="")
    if mesh.is_edge_manifold(False) and mesh.is_vertex_manifold():
        print(f"   volume {mesh.get_volume() / 1000:.2f} cm^3")
    else:
        print("   (mesh is open: no volume)")

    rng = np.random.default_rng(0)
    o3d.utility.random.seed(0)                                       # same planes, same labels on every run
    pts, nrm = sample(mesh)
    keep = pts[:, 2] > 1.5                                           # ignore the flat base we added
    pts, nrm = pts[keep], nrm[keep]
    planes, rest = find_planes(pts, nrm, thresh=args.plane_tol, min_pts=args.min_points)
    print(f"\nplanes ({len(planes)}):")
    for k, p in enumerate(planes):
        n = p["n"] if p["n"][2] >= 0 or abs(p["n"][2]) < 0.3 else -p["n"]
        area = len(p["idx"]) * 0.4 ** 2
        print(f"  P{k}: normal ({n[0]:+.3f} {n[1]:+.3f} {n[2]:+.3f})  area {area:7.1f} mm^2  flatness {p['rms']:.2f} mm RMS  "
              f"centre ({p['c'][0]:.1f} {p['c'][1]:.1f} {p['c'][2]:.1f})")
    cyl = find_cylinders(pts, nrm, rest, rng, min_pts=args.min_points)
    print(f"\ncylinders ({len(cyl)}):")
    cyl = [c for c in cyl if c['arc'] >= 60]                          # a sliver of arc is not a reliable diameter
    for k, c in enumerate(cyl):
        print(f"  C{k}: diameter {2 * c['r']:.2f} mm  length {c['len']:.1f} mm  covers {c['arc']:.0f} deg of the circumference  "
              f"axis ({c['a'][0]:+.3f} {c['a'][1]:+.3f} {c['a'][2]:+.3f})  roundness {c['rms']:.2f} mm RMS")
    print("\ndistances between near-parallel planes (within 6 degrees; mean of both directions, sorted):")
    shown = False
    rows = []
    for i in range(len(planes)):
        for j in range(i + 1, len(planes)):
            ni, nj = planes[i]["n"], planes[j]["n"]
            ang = np.degrees(np.arccos(min(1.0, abs(ni @ nj))))
            if ang <= 6.0:
                dc = planes[j]["c"] - planes[i]["c"]
                d1, d2 = abs(dc @ ni), abs(dc @ nj)
                if min(d1, d2) > 0.5:
                    rows.append((0.5 * (d1 + d2), i, j, ang, abs(d1 - d2)))
    for d, i, j, ang, spread in sorted(rows, key=lambda r: -r[0]):
        warn = "  (faces not parallel in the scan: depends on where you measure)" if ang > 2 else ""
        print(f"  P{i} - P{j}: {d:.2f} mm  (angle {ang:.1f} deg, the two directions differ by {spread:.2f} mm){warn}")
        shown = True
    if not shown:
        print("  none")


if __name__ == "__main__":
    main()
