"""Compare a scan of the printed reference part (cad/refpart.stl) with its true shape.

    python refcheck.py SCAN_DIR            (SCAN_DIR has recon/mesh_open.stl)

Writes recon/refcheck.txt (report), recon/refcheck.png (error colour map) and recon/refcheck.json.

The scan is aligned to the part, then three things are reported:
  surface      distance from the scan to the true surface, and how much of the part was seen
  dimensions   flat faces and cylinders are fitted in the scan and compared with cad/refpart_dims.toml
  scale        the signed error explained as  uniform offset + horizontal scale + vertical scale
               ("vertical" is the platter axis of the scan, however the part was lying)
"""
import argparse
import json
import os
import tomllib

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from merge import register, to_cloud

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
STL = os.path.join(ROOT, "cad", "refpart.stl")
MEASURED = os.path.join(ROOT, "cad", "refpart_dims.toml")
EDGE_MARGIN = 1.5                        # mm: the Kinect rounds edges, so faces are judged away from them
MIN_POINTS = 60
SEEN_WITHIN = 2.0                        # mm: part surface with scan this close counts as seen, accurate or not

# name: (axis, face A, face B); a face is (outward normal sign, position on that axis in the STL).
# The result is the distance between the two faces.
DIMENSIONS = {
    "length":         (0, (-1, -40.0), (1, 40.0)),
    "width":          (1, (-1, -27.5), (1, 27.5)),
    "height":         (2, None, (1, 40.0)),          # from the platter (only when the part stood upright)
    "tower_length":   (0, (-1, -40.0), (1, -15.0)),
    "tower_and_step": (0, (-1, -40.0), (1, 0.0)),
    "tower_rise":     (2, (1, 16.0), (1, 40.0)),
    "step_rise":      (2, (1, 16.0), (1, 28.0)),
    "boss_height":    (2, (1, 16.0), (1, 30.0)),
    "slot_width":     (1, (1, 2.5), (-1, 14.5)),
    "slot_depth":     (2, (1, 26.0), (1, 40.0)),
    "bore_depth":     (2, (1, 10.0), (1, 16.0)),
}
# name: (centre x, centre y, radius, z from, z to)
CYLINDERS = {"boss_diameter": (28.0, 12.0, 9.0, 16.0, 30.0), "bore_diameter": (15.0, -10.0, 9.0, 10.0, 16.0)}


def load_truth():
    m = o3d.io.read_triangle_mesh(STL)
    m.merge_close_vertices(1e-4)
    m.remove_duplicated_vertices()
    m.remove_degenerate_triangles()
    m.compute_triangle_normals()
    return m


def edge_points(mesh, angle=20.0, spacing=0.2):
    """Points along the sharp edges of the true part."""
    v, f, n = np.asarray(mesh.vertices), np.asarray(mesh.triangles), np.asarray(mesh.triangle_normals)
    seen, pts = {}, []
    for i, tri in enumerate(f):
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            key = (min(a, b), max(a, b))
            if key in seen and n[i] @ n[seen[key]] < np.cos(np.radians(angle)):
                k = int(np.linalg.norm(v[a] - v[b]) / spacing) + 2
                pts.append(v[a] + np.linspace(0, 1, k)[:, None] * (v[b] - v[a]))
            seen[key] = i
    return np.vstack(pts)


def closest(scene, pts):
    """Closest true surface point, its normal, and the signed error along that normal (+ = scan is outside)."""
    r = scene.compute_closest_points(o3d.core.Tensor(pts.astype(np.float32)))
    q, n = r["points"].numpy().astype(float), r["primitive_normals"].numpy().astype(float)
    return q, n, np.sum((pts - q) * n, axis=1)


def fit_scale(p, n, d):
    """d = b + t.n + w.(p x n) + eh (x nx + y ny) + ev (z nz), robustly. p, n in the SCAN frame."""
    p = p - p.mean(0)
    A = np.c_[np.ones(len(p)), n, np.cross(p, n), p[:, 0] * n[:, 0] + p[:, 1] * n[:, 1], p[:, 2] * n[:, 2]]
    w = np.ones(len(p))
    for _ in range(10):
        x = np.linalg.lstsq(A * w[:, None], d * w, rcond=None)[0]
        res = np.abs(d - A @ x)
        c = max(2.0 * np.median(res), 0.05)
        w = np.sqrt(np.minimum(1.0, c / np.maximum(res, 1e-9)))
    return {"offset_mm": float(x[0]), "horizontal_pct": float(100 * x[7]), "vertical_pct": float(100 * x[8])}


def colour_map(path, pts, err, limit=1.5, size=520):
    """Three views of the scan points: blue = inside the true surface, grey = right, red = outside."""
    t = np.clip(err / limit, -1, 1)[:, None]
    grey, red, blue = np.array([190, 190, 190]), np.array([40, 40, 220]), np.array([220, 100, 40])     # BGR
    col = np.where(t > 0, grey + t * (red - grey), grey - t * (blue - grey)).astype(np.uint8)
    c = (pts.max(0) + pts.min(0)) / 2
    p = pts - c
    k = (size - 40) / np.linalg.norm(np.ptp(pts, axis=0))           # fits from any direction
    views = []
    for name, az, el in (("top", 0, 90), ("front left", 35, 30), ("back right", 215, 30)):
        a, e = np.radians(az), np.radians(el)
        right = np.array([np.cos(a), np.sin(a), 0])
        fwd = np.array([-np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), -np.sin(e)])
        up = np.cross(right, fwd)
        u = (size / 2 + k * (p @ right)).astype(int)
        v = (size / 2 - k * (p @ up)).astype(int)
        img = np.full((size, size, 3), 30, np.uint8)
        for i in np.argsort(-(p @ fwd)):                      # far first
            cv2.circle(img, (int(u[i]), int(v[i])), 1, col[i].tolist(), -1)
        cv2.putText(img, name, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1, cv2.LINE_AA)
        views.append(img)
    img = np.hstack(views)
    cv2.putText(img, f"blue = {limit} mm inside, red = {limit} mm outside", (12, size - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.imwrite(path, img)


def check(scan_dir, log=print):
    recon = os.path.join(scan_dir, "recon")
    mp = os.path.join(recon, "mesh_open.stl")
    if not os.path.exists(mp):
        raise SystemExit(f"{mp} not found: build the scan first")
    mesh = o3d.io.read_triangle_mesh(mp)
    if len(mesh.triangles) == 0:
        raise SystemExit(f"{mp}: empty mesh")
    mesh.compute_triangle_normals()
    scan = to_cloud(mesh, 0.3)
    part = load_truth()
    log("aligning the scan to the reference part...")
    T, _ = register(to_cloud(part, 0.3), scan, "any", log=lambda *a: None)       # part -> scan
    R, t = T[:3, :3], T[:3, 3]
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(part))

    ps = np.asarray(scan.points)
    pp = (ps - t) @ R                                                            # scan points in part coordinates
    q, n, d = closest(scene, pp)
    edges = cKDTree(edge_points(part))
    core = (edges.query(q)[0] > EDGE_MARGIN) & (np.abs(d) < 3.0)

    # how much of the part was seen (the lowest 3 mm are cut off with the platter)
    truth = np.asarray(to_cloud(part, 0.5).points)
    zs = (truth @ R.T + t)[:, 2]
    seen = cKDTree(pp).query(truth)[0] < SEEN_WITHIN
    cover = float(seen[zs > zs.min() + 3.5].mean())
    off = float((np.abs(d) > 3.0).mean())
    if off > 0.2 or np.median(np.abs(d)) > 1.5:
        raise SystemExit(f"this does not look like the reference part ({100 * off:.0f}% of the scan is over 3 mm away)")

    target = {}
    if os.path.exists(MEASURED):
        with open(MEASURED, "rb") as fh:
            target = tomllib.load(fh)

    def face(axis, sign, pos):
        sel = core & (n[:, axis] * sign > 0.99) & (np.abs(q[:, axis] - pos) < 0.05)
        if sel.sum() < MIN_POINTS:
            return None
        return float(np.median(pp[sel, axis]))

    up = R.T @ np.array([0.0, 0, 1])                       # platter normal in part coordinates
    dims = []
    for name, (axis, fa, fb) in DIMENSIONS.items():
        nominal = abs(fb[1] - (fa[1] if fa else 0.0))
        b = face(axis, *fb)
        if fa is None:                                     # height above the platter: upright scans only
            a = None
            if up[2] > 0.99 and b is not None:
                a = float(b - np.median((pp @ R.T + t)[core & (n[:, 2] > 0.99) & (np.abs(q[:, 2] - fb[1]) < 0.05), 2]))
        else:
            a = face(axis, *fa)
        got = None if a is None or b is None else abs(b - a)
        dims.append((name, nominal, got))
    for name, (cx, cy, r, z0, z1) in CYLINDERS.items():
        rad = np.hypot(q[:, 0] - cx, q[:, 1] - cy)
        sel = core & (np.abs(n[:, 2]) < 0.1) & (np.abs(rad - r) < 0.1) & (q[:, 2] > z0) & (q[:, 2] < z1)
        got = None
        if sel.sum() >= MIN_POINTS:
            xy = pp[sel, :2]
            A = np.c_[2 * xy, np.ones(len(xy))]
            s = np.linalg.lstsq(A, (xy ** 2).sum(1), rcond=None)[0]
            got = float(2 * np.sqrt(s[2] + s[0] ** 2 + s[1] ** 2))
        dims.append((name, 2 * r, got))

    scale = fit_scale(ps[core], n[core] @ R.T, d[core])
    surface = {"mean_mm": float(np.abs(d).mean()), "p95_mm": float(np.percentile(np.abs(d), 95)),
               "bias_mm": float(d[core].mean()), "covered_pct": 100 * cover}
    rows, errs = [], []
    lines = [f"reference check of {os.path.basename(os.path.normpath(scan_dir))}", "",
             f"surface error   mean {surface['mean_mm']:.2f} mm, 95% within {surface['p95_mm']:.2f} mm",
             f"seen            {surface['covered_pct']:.0f}% of the part", "",
             f"{'dimension':16s}{'true':>8s}{'scan':>8s}{'error':>8s}"]
    for name, nominal, got in dims:
        want = float(target.get(name, nominal))
        src = "" if name in target else "  (design value)"
        if got is None:
            lines.append(f"{name:16s}{want:8.2f}{'-':>8s}{'-':>8s}  not seen")
        else:
            errs.append(got - want)
            lines.append(f"{name:16s}{want:8.2f}{got:8.2f}{got - want:+8.2f}{src}")
        rows.append({"name": name, "true": want, "measured_part": name in target, "scan": got})
    if errs:
        lines += ["", f"dimension error  mean {np.mean(errs):+.2f} mm, typical {np.sqrt(np.mean(np.square(errs))):.2f} mm (rms)"]
    lines += ["", f"scale fit       horizontal {scale['horizontal_pct']:+.2f}%, vertical {scale['vertical_pct']:+.2f}%, "
                  f"surface offset {scale['offset_mm']:+.2f} mm (+ = scan is bigger)"]
    if not target:
        lines += ["", "NOTE: compared with design values. Measure the print with calipers and fill cad/refpart_dims.toml."]
    report = "\n".join(lines) + "\n"
    with open(os.path.join(recon, "refcheck.txt"), "w") as fh:
        fh.write(report)
    with open(os.path.join(recon, "refcheck.json"), "w") as fh:
        json.dump({"surface": surface, "scale": scale, "dimensions": rows}, fh, indent=2)
    colour_map(os.path.join(recon, "refcheck.png"), ps, d)
    log(report)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("scan")
    check(ap.parse_args().scan)
