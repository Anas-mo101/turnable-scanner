"""Merge several scans of the same object into one mesh.

Each input is a finished scan (scans/NAME/recon/mesh_open.stl: millimetres, Z up, platter at z = 0, axis at the
origin).  The scans may differ in camera height (the object stays as it was) and/or in how the object lies on the
platter (flipped over, on its side).  The first scan is the reference; every further scan is registered to the
ones already merged:

  1. start poses: the object's six possible "face up" orientations (or just the upright one with --orient same)
     x 36 turns about the vertical axis, each followed by a coarse point-to-plane ICP;
  2. the best start is refined with two finer ICP passes (corr. distance 2.5 mm, then 1 mm);
  3. the aligned scans are resampled to oriented points, merged on a 0.3 mm grid (overlapping views average out;
     --fill: keep the first scan whole and only fill its gaps from the others) and turned into one surface by
     Poisson reconstruction.

Output (scans/OUT/recon): mesh_open.stl (the merged surface, low-confidence areas trimmed: use for measuring),
mesh.stl / mesh.ply (the same without trimming, always closed), merge.json (inputs, transforms, quality), preview.png.

    python3 merge.py OUT SCAN_A SCAN_B [SCAN_C ...] [--orient same|any] [--scans-dir ../scans]
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from closemesh import is_closed, boundary_loops, poisson_close, poisson_from_points      # noqa: E402

REG = o3d.pipelines.registration


def rot(axis, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    R = {"x": [[1, 0, 0], [0, c, -s], [0, s, c]], "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]],
         "z": [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[axis]
    T = np.eye(4)
    T[:3, :3] = R
    return T


def load_mesh(path):
    m = o3d.io.read_triangle_mesh(path)
    if len(m.triangles) == 0:
        raise SystemExit(f"{path}: empty mesh")
    m.compute_vertex_normals()
    m.compute_triangle_normals()
    return m


def to_cloud(mesh, spacing):
    n = int(max(3000, mesh.get_surface_area() / spacing ** 2))
    return mesh.sample_points_uniformly(n, use_triangle_normal=True)


def down(pcd, voxel):
    return pcd.voxel_down_sample(voxel)


def transformed(pcd, T):
    q = o3d.geometry.PointCloud(pcd)
    q.transform(T)
    return q


def icp(src, tgt, corr, init, iters=40):
    return REG.registration_icp(src, tgt, corr, init, REG.TransformationEstimationPointToPlane(),
                                REG.ICPConvergenceCriteria(max_iteration=iters, relative_fitness=1e-6, relative_rmse=1e-6))


def score(r, corr):
    return r.fitness - 0.5 * r.inlier_rmse / corr


def constraint(src, tgt, corr=1.5):
    """How well do the surfaces the two scans share fix the position? Returns (share, direction) of the
    weakest direction: share = mean squared normal component along it (1/3 each if the normals point every which
    way, near 0 if the shared surfaces are all parallel to that direction, e.g. only vertical walls)."""
    tree = o3d.geometry.KDTreeFlann(tgt)
    tn = np.asarray(tgt.normals)
    A = np.zeros((3, 3))
    n = 0
    for p in np.asarray(src.points)[::2]:
        _, idx, d = tree.search_knn_vector_3d(p, 1)
        if d[0] < corr ** 2:
            A += np.outer(tn[idx[0]], tn[idx[0]])
            n += 1
    w, V = np.linalg.eigh(A / max(n, 1))
    return float(w[0]), V[:, 0]


def refine(src_pcd, tgt_pcd, T, passes=((2.5, 60), (1.0, 80))):
    src_f, tgt_f = down(src_pcd, 1.0), down(tgt_pcd, 1.0)
    for corr, its in passes:
        T = icp(src_f, tgt_f, corr, T, its).transformation
    return T


def register(src_pcd, tgt_pcd, orient="any", step=10, log=print):
    """Rigid transform that maps src onto tgt (both oriented point clouds, mm). Returns (T, info)."""
    tgt_c = down(tgt_pcd, 3.0)
    src_c = down(src_pcd, 3.0)
    tgt_cen = np.asarray(tgt_pcd.points).mean(0)
    src_cen = np.asarray(src_pcd.points).mean(0)
    bases = {"up": np.eye(4)}
    if orient == "any":
        bases.update({"flipped": rot("x", 180), "side+y": rot("x", 90), "side-y": rot("x", -90),
                      "side+x": rot("y", 90), "side-x": rot("y", -90)})
    cands = []
    for name, B in bases.items():
        for yaw in range(0, 360, step):
            R = rot("z", yaw) @ B
            R[:3, 3] = tgt_cen - R[:3, :3] @ src_cen                  # centroids on top of each other
            r = icp(src_c, tgt_c, 6.0, R, 30)
            cands.append((score(r, 6.0), name, yaw, r))
    cands.sort(key=lambda c: -c[0])
    best = cands[0]
    # runner-up = best candidate that ended in a clearly different pose (a symmetric part gives several)
    def differs(a, b):
        d = np.linalg.inv(a) @ b
        return np.degrees(np.arccos(np.clip((np.trace(d[:3, :3]) - 1) / 2, -1, 1))) > 15 or np.linalg.norm(d[:3, 3]) > 8
    second = next((c for c in cands[1:] if differs(best[3].transformation, c[3].transformation)), None)
    log(f"      start: {best[1]}, turn {best[2]} deg -> coarse fit {best[3].fitness * 100:.0f}% of points within 6 mm"
        + (f"; next best different pose {second[3].fitness * 100:.0f}% ({second[1]}, {second[2]} deg)" if second else ""))
    T = refine(src_pcd, tgt_pcd, best[3].transformation)
    tgt_f = down(tgt_pcd, 1.0)
    src_f = down(src_pcd, 1.0)
    # residual of the overlapping part: nearest-neighbour distance of the aligned source to the target
    d = np.asarray(transformed(src_f, T).compute_point_cloud_distance(tgt_f))
    over = d < 3.0
    share, wdir = constraint(transformed(src_f, T), tgt_f)
    info = {"weak_share": share, "weak_dir": wdir.tolist(), "start": best[1], "start_turn_deg": best[2], "overlap": float(over.mean()),
            "residual_median_mm": float(np.median(d[over])) if over.any() else None,
            "residual_p90_mm": float(np.percentile(d[over], 90)) if over.any() else None,
            "ambiguous": bool(second is not None and score(second[3], 6.0) > score(best[3], 6.0) - 0.03)}
    return T, info


FILL_GAP = 2.0                       # mm: more than the disagreement between scans, less than a thin wall


def fill_gaps(clouds, gap=FILL_GAP, log=print):
    """Keep the first cloud whole; from each further one keep only what is not covered yet. A point is covered if
    an earlier scan has a point within `gap` facing roughly the same way (the far side of a thin wall does not
    count). Averaging instead would pull the good surface towards wherever the other scans disagree with it."""
    pts, nrm = np.asarray(clouds[0].points), np.asarray(clouds[0].normals)
    for i, c in enumerate(clouds[1:], 2):
        p, n = np.asarray(c.points), np.asarray(c.normals)
        have = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
        have.normals = o3d.utility.Vector3dVector(nrm)
        have = have.voxel_down_sample(1.0)       # thinned, so that 24 neighbours reach right across the gap
        near = cKDTree(np.asarray(have.points)).query(p, k=24, distance_upper_bound=gap, workers=-1)[1]
        facing = np.vstack([np.asarray(have.normals), np.zeros((1, 3))])[near]         # index len = no neighbour
        new = ~(np.einsum("ij,ikj->ik", n, facing) > 0.3).any(axis=1)
        log(f"   scan {i} fills {100 * new.mean():.0f}% of its surface")
        pts, nrm = np.vstack([pts, p[new]]), np.vstack([nrm, n[new]])
    return pts, nrm


def fuse(clouds, voxel=0.3, depth=9, trim=0.03, fill=False, log=print):
    if not fill:
        pts = np.vstack([np.asarray(c.points) for c in clouds])
        nrm = np.vstack([np.asarray(c.normals) for c in clouds])
    else:
        pts, nrm = fill_gaps(clouds, log=log)
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
    pcd.normals = o3d.utility.Vector3dVector(nrm)
    pcd = pcd.voxel_down_sample(voxel)
    n = np.asarray(pcd.normals)
    pcd.normals = o3d.utility.Vector3dVector(n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9))
    log(f"   fusing {len(pts)} points -> {len(pcd.points)} on a {voxel} mm grid; Poisson depth {depth}")
    full = poisson_from_points(pcd, depth, 0.0, verbose=False)         # closed, patched; unseen areas are guessed
    # lowest-confidence surface left out. Trimming can cut a whole face (an underside only one scan saw) loose
    # from the rest: keep any sizeable piece, not just the largest
    open_m = poisson_from_points(pcd, depth, trim, verbose=False, keep_share=0.05)
    return open_m, full, pcd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", help="name of the merged scan (a new folder in the scans directory)")
    ap.add_argument("scans", nargs="+", help="two or more scan names (or recon/mesh_open.stl paths)")
    ap.add_argument("--scans-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scans"))
    ap.add_argument("--orient", choices=["same", "any"], default="any",
                    help="same: the object has not moved between the scans, only the camera height; "
                         "any: also tries flipped and on-its-side starts (default)")
    ap.add_argument("--rounds", type=int, default=2, help="re-alignment rounds of every scan against all the others (3+ scans)")
    ap.add_argument("--fill", action="store_true",
                    help="keep the first scan whole and only fill its gaps from the others, instead of averaging them all")
    ap.add_argument("--voxel", type=float, default=0.3, help="merge grid, mm")
    ap.add_argument("--max-tris", type=int, default=800000, help="decimate the output meshes above this many triangles")
    ap.add_argument("--depth", type=int, default=9, help="Poisson depth")
    ap.add_argument("--trim", type=float, default=0.03, help="fraction of the lowest-confidence surface left out of mesh_open.stl")
    a = ap.parse_args()
    if len(a.scans) < 2:
        raise SystemExit("need at least two scans to merge")
    t0 = time.time()
    root = os.path.abspath(a.scans_dir)
    paths = [s if os.path.exists(s) and os.path.isfile(s) else os.path.join(root, s, "recon", "mesh_open.stl") for s in a.scans]
    for p in paths:
        if not os.path.exists(p):
            raise SystemExit(f"{p}: not found (build that scan first)")
    meshes = [load_mesh(p) for p in paths]
    for s, m in zip(a.scans, meshes):
        v = np.asarray(m.vertices)
        print(f"   {s}: {len(v)} vertices, {m.get_surface_area():.0f} mm2, size "
              + " x ".join(f"{x:.1f}" for x in v.max(0) - v.min(0)) + " mm")
    clouds = [to_cloud(m, 0.35) for m in meshes]
    aligned = [clouds[0]]
    transforms = [np.eye(4)]
    infos = [{"name": a.scans[0], "role": "reference"}]
    print(f"registering {len(clouds) - 1} scan(s) to {a.scans[0]}...")
    for i in range(1, len(clouds)):
        print(f"   {a.scans[i]}")
        so_far = o3d.geometry.PointCloud()
        for c in aligned:
            so_far += c
        T, info = register(clouds[i], so_far, a.orient)
        print(f"      aligned: {info['overlap'] * 100:.0f}% of this scan overlaps what is already there, "
              f"median distance {info['residual_median_mm']:.2f} mm, 90% within {info['residual_p90_mm']:.2f} mm"
              + ("   WARNING: another pose fits almost as well; check the result" if info["ambiguous"] else ""))
        if info["overlap"] < 0.3:
            print("      WARNING: little overlap; these scans may not show the same part of the object")
        aligned.append(transformed(clouds[i], T))
        transforms.append(T)
        infos.append({"name": a.scans[i], "transform": T.tolist(), **info})
    if len(clouds) > 2 and a.rounds > 0:
        # the scans were placed one after the other; now re-align each against all the others, so that later
        # scans can fix directions the earlier ones left loose (the reference scan stays where it is)
        for rnd in range(a.rounds):
            moved = 0.0
            for i in range(1, len(clouds)):
                rest = o3d.geometry.PointCloud()
                for j, c in enumerate(aligned):
                    if j != i:
                        rest += c
                dT = refine(aligned[i], rest, np.eye(4), passes=((1.5, 60), (0.8, 80)))
                moved = max(moved, float(np.linalg.norm(dT[:3, 3])))
                aligned[i] = transformed(aligned[i], dT)
                transforms[i] = dT @ transforms[i]
                infos[i]["transform"] = transforms[i].tolist()
                if rnd == a.rounds - 1:                       # constraint as it stands after the last round
                    sh, wd = constraint(down(aligned[i], 1.0), down(rest, 1.0))
                    infos[i]["weak_share"], infos[i]["weak_dir"] = sh, wd.tolist()
            print(f"   refinement round {rnd + 1}: largest shift {moved:.2f} mm")
    for inf in infos[1:]:                                       # reported once, after the final alignment
        if inf["weak_share"] < 0.03:
            wd = np.array(inf["weak_dir"])
            print(f"   WARNING: {inf['name']}: the surfaces it shares with the other scans hardly fix its position along "
                  f"({wd[0]:+.2f} {wd[1]:+.2f} {wd[2]:+.2f}); expect an offset of a fraction of a mm to 1 mm there. "
                  f"Add a scan with the object in another orientation (e.g. lying on its side) to pin it down")
    print("merging...")
    open_m, full, pcd = fuse(aligned, a.voxel, a.depth, a.trim, a.fill)
    if all(i.get("start", "up") == "up" for i in infos):
        # the object stood the same way in every scan: its base was cut off the platter in all of them, so close
        # it the way a single scan is closed (wall straight down to the platter, flat bottom)
        print("closing the base like a single scan...")
        full = poisson_close(open_m, depth=a.depth)
    if len(open_m.triangles) > a.max_tris:
        open_m = open_m.simplify_quadric_decimation(a.max_tris)
    if len(full.triangles) > a.max_tris:
        full = full.simplify_quadric_decimation(a.max_tris)

    out = os.path.join(root, a.out, "recon")
    os.makedirs(out, exist_ok=True)
    o3d.io.write_triangle_mesh(os.path.join(out, "mesh_open.stl"), open_m)
    o3d.io.write_triangle_mesh(os.path.join(out, "mesh.stl"), full)
    o3d.io.write_triangle_mesh(os.path.join(out, "mesh.ply"), full)
    o3d.io.write_point_cloud(os.path.join(out, "points.ply"), pcd)
    v = np.asarray(full.vertices)
    holes = len([l for l in boundary_loops(np.asarray(open_m.triangles)) if len(l) > 20])
    rep = {"inputs": infos, "orient": a.orient, "fusion": "fill" if a.fill else "average", "closed": bool(is_closed(full)), "open_mesh_holes": holes,
           "size_mm": (v.max(0) - v.min(0)).tolist()}
    json.dump(rep, open(os.path.join(out, "merge.json"), "w"), indent=1)
    try:
        from reconstruct import render_views
        full.vertex_colors = o3d.utility.Vector3dVector()
        small = full.simplify_quadric_decimation(60000) if len(full.triangles) > 60000 else full
        cv2.imwrite(os.path.join(out, "preview.png"), render_views(small))
    except Exception as e:
        print("preview skipped:", e)
    print(f"merged mesh: {len(full.vertices)} vertices, size x {rep['size_mm'][0]:.1f}  y {rep['size_mm'][1]:.1f}  z {rep['size_mm'][2]:.1f} mm")
    print(f"watertight (closed and manifold): {rep['closed']}; open mesh (trimmed) has {holes} hole(s) left")
    print(f"done in {time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
