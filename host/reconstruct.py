"""Reconstruct a mesh from a turntable capture (depth_NNN.png, color_NNN.png, meta.json).

    /mount/nvme/turntable-scanner/.venv/bin/python reconstruct.py ../scans/mug

How it works
  1. You click two points on frame 0 (saved to setup.json, so only once per setup):
       a) a bare spot on the platter top  -> gives the platter plane, so the turntable's "up" direction
       b) the middle of the object        -> a first guess of where the rotation axis is
  2. The axis position and tilt are refined from the data: the known turntable angles must make all
     poses overlap, so the script searches for the axis that makes them overlap best (the rotation
     direction is found the same way).
  3. Every frame is cropped to a cylinder around the axis (the object, not the room), then fused
     into one TSDF volume using the known angles as camera poses.
  4. A mesh is extracted, cleaned, put in a Z-up frame (origin = platter centre), closed (holes filled so it
     is watertight, see closemesh.py) and saved.

Output (in <scan>/recon/): mesh.ply (colour), mesh.stl, points.ply, axis.json, preview.png
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
import open3d as o3d
from axiscal import Calibrator, depth_normals, make_cloud
from closemesh import close_mesh, is_closed, poisson_close, report as mesh_report
from scipy.optimize import minimize
from scipy.spatial import cKDTree

# ---------------------------------------------------------------- geometry helpers


CALIB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kinect_calib.json")


def normalize(v):
    return v / np.linalg.norm(v)


def rodrigues(axis, angle):
    """Rotation matrix for a rotation of `angle` radians about the unit vector `axis`."""
    k = normalize(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def plane_basis(n):
    """Two unit vectors e1, e2 perpendicular to n (and to each other)."""
    ref = np.array([0.0, 1.0, 0.0]) if abs(n[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = normalize(np.cross(n, ref))
    e2 = np.cross(n, e1)
    return e1, e2


def backproject(depth_mm, K):
    h, w = depth_mm.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    z = depth_mm.astype(np.float32) / 1000.0
    x = (u - K["cx"]) * z / K["fx"]
    y = (v - K["cy"]) * z / K["fy"]
    return np.dstack([x, y, z]).astype(np.float64), depth_mm > 0


def clean_depth(depth):
    """Drop flying pixels at depth edges."""
    med = cv2.medianBlur(depth, 3)
    bad = np.abs(depth.astype(np.int32) - med.astype(np.int32)) > 15
    out = depth.copy()
    out[bad] = 0
    return out


# ---------------------------------------------------------------- setup (two clicks)


def pick_points(color_bgr):
    pts = []
    labels = ["1) click a BARE spot on the platter top", "2) click the MIDDLE of the object"]
    base = color_bgr.copy()

    def redraw():
        img = base.copy()
        for p, c in zip(pts, [(0, 255, 255), (0, 255, 0)]):
            cv2.circle(img, p, 5, c, 2)
        text = labels[len(pts)] if len(pts) < 2 else "Enter = accept, r = redo, q = quit"
        cv2.putText(img, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4)
        cv2.putText(img, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.imshow("setup", img)

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 2:
            pts.append((x, y))
            redraw()

    cv2.namedWindow("setup")
    cv2.setMouseCallback("setup", on_mouse)
    redraw()
    while True:
        k = cv2.waitKey(30) & 0xFF
        if k == ord("r"):
            pts.clear()
            redraw()
        elif k in (13, 10) and len(pts) == 2:
            break
        elif k in (ord("q"), 27):
            raise SystemExit("setup cancelled")
    cv2.destroyAllWindows()
    return pts


def point_at(P, valid, u, v, r=4):
    """Median 3D point around pixel (u, v) using valid depth only."""
    win = P[max(0, v - r): v + r + 1, max(0, u - r): u + r + 1]
    ok = valid[max(0, v - r): v + r + 1, max(0, u - r): u + r + 1]
    if ok.sum() < 5:
        raise SystemExit(f"no depth around pixel ({u},{v}): click somewhere with valid depth")
    return np.median(win[ok], axis=0)


def fit_plane(points, thresh=0.0025):
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    model, inl = pcd.segment_plane(distance_threshold=thresh, ransac_n=3, num_iterations=1000)
    n = np.array(model[:3])
    n /= np.linalg.norm(n)
    return n, np.asarray(inl)


# ---------------------------------------------------------------- object segmentation


def crop_mask(P, valid, n, o, radius, hmin, hmax):
    """Pixels inside the cylinder around the axis (point o, direction n)."""
    rel = P - o
    h = rel @ n
    lat = np.linalg.norm(rel - h[..., None] * n, axis=-1)
    return valid & (h >= hmin) & (h <= hmax) & (lat <= radius)


def object_cloud(P, mask, npts, rng):
    pts = P[mask]
    if len(pts) < 200:
        return pts
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
    pcd = pcd.voxel_down_sample(0.003)
    pcd, _ = pcd.remove_statistical_outlier(20, 2.0)
    if len(pcd.points) > 50:
        labels = np.array(pcd.cluster_dbscan(eps=0.012, min_points=15))
        if labels.size and labels.max() >= 0:
            big = np.bincount(labels[labels >= 0]).argmax()
            pcd = pcd.select_by_index(np.where(labels == big)[0])
    pts = np.asarray(pcd.points)
    if len(pts) > npts:
        pts = pts[rng.choice(len(pts), npts, replace=False)]
    return pts


# ---------------------------------------------------------------- axis calibration

MAX_RES = 320  # TSDF volume resolution cap (320^3 voxels, about 1 GB)
TAU = 0.008  # residuals are clipped at 8 mm so non-overlapping parts do not dominate


def axis_params(x, n0, c0):
    e1, e2 = plane_basis(n0)
    n = normalize(n0 + x[2] * e1 + x[3] * e2)
    c = c0 + x[0] * e1 + x[1] * e2
    return n, c


def calib_cost(x, n0, c0, sign, clouds, trees, thetas, pairs, return_rms=False):
    n, c = axis_params(x, n0, c0)
    total, count = 0.0, 0
    for i, j in pairs:
        R = rodrigues(n, sign * (thetas[i] - thetas[j]))
        moved = (clouds[j] - c) @ R.T + c           # frame j's points as seen in frame i
        d = np.minimum(trees[i].query(moved)[0], TAU)
        total += float(np.mean(d ** 2))
        count += 1
    cost = total / max(count, 1)
    return np.sqrt(cost) if return_rms else cost * 1e6


def calibrate(n0, c0, clouds, thetas, offsets):
    n = len(clouds)
    trees = [cKDTree(c) for c in clouds]
    pairs = [(i, (i + k) % n) for i in range(n) for k in offsets]
    best = None
    for sign in (+1, -1):
        args = (n0, c0, sign, clouds, trees, thetas, pairs)
        x0 = np.zeros(4)
        simplex = np.vstack([x0] + [x0 + np.eye(4)[k] * s for k, s in enumerate([0.01, 0.01, 0.02, 0.02])])
        res = minimize(calib_cost, x0, args=args, method="Nelder-Mead",
                       options={"initial_simplex": simplex, "xatol": 1e-4, "fatol": 1e-4, "maxiter": 250})
        rms0 = calib_cost(x0, *args, return_rms=True)
        rms1 = calib_cost(res.x, *args, return_rms=True)
        print(f"   direction {sign:+d}: residual {rms0 * 1000:.2f} -> {rms1 * 1000:.2f} mm (clipped RMS)")
        if best is None or rms1 < best[0]:
            best = (rms1, sign, res.x, rms0)
    rms1, sign, x, rms0 = best
    n_new, c_new = axis_params(x, n0, c0)
    return n_new, c_new, sign, rms0, rms1


# ---------------------------------------------------------------- preview renderer


def cut_base(mesh, scale, cut_mm, min_piece, min_cut_mm=0.0, fallback_mm=6.0):
    """Level the mesh on the fused platter and cut the object off it with a flat, clean bottom edge.

    The platter was fused together with the object, so its surface is in the mesh near z = 0.  A plane is fitted
    to the upward-facing vertices there, the mesh is moved so that plane is exactly z = 0, and everything below
    the cut height is clipped away (a straight cut, so the bottom loop is clean).  Below the cut the object's
    walls cannot be told from the platter; closing extends them straight down, which is only that small height.
    """
    mm = 1.0 if scale == 1000.0 else 0.001
    mesh.compute_vertex_normals()
    v = np.asarray(mesh.vertices)
    vn = np.asarray(mesh.vertex_normals)
    cand = v[(np.abs(v[:, 2]) < 3 * mm) & (vn[:, 2] > 0.9)]
    if len(cand) < 200:
        cut = fallback_mm * mm
        print(f"   base: WARNING too little platter in the mesh to fit its plane (check the platter click); "
              f"cutting at --min-height, {fallback_mm:.1f} mm")
    else:
        keep = np.ones(len(cand), bool)
        for _ in range(6):                                   # robust plane z = a x + b y + c
            A = np.c_[cand[keep, :2], np.ones(keep.sum())]
            coef = np.linalg.lstsq(A, cand[keep, 2], rcond=None)[0]
            r = cand[:, 2] - np.c_[cand[:, :2], np.ones(len(cand))] @ coef
            sd = 1.4826 * np.median(np.abs(r[keep]))
            keep = np.abs(r) < max(3 * sd, 0.1 * mm)
        nrm = normalize(np.array([-coef[0], -coef[1], 1.0]))
        tilt = np.degrees(np.arccos(nrm[2]))
        # rotate the platter normal onto +z, then shift the plane to z = 0
        ax = np.cross(nrm, [0, 0, 1.0])
        R = rodrigues(normalize(ax), np.arcsin(min(1.0, np.linalg.norm(ax)))) if np.linalg.norm(ax) > 1e-9 else np.eye(3)
        mesh.rotate(R, center=(0, 0, 0))
        p0 = R @ np.array([0, 0, coef[2]])
        mesh.translate((0, 0, -p0[2]))
        # Default: above the platter noise AND above the TSDF truncation band, where wall and platter blend into a
        # flared fillet (measured: the outline grows by ~2 mm per side in the bottom 3 mm).
        cut = (cut_mm if cut_mm is not None else max(0.6, 3 * sd / mm, min_cut_mm)) * mm
        print(f"   base: platter plane fitted on {keep.sum()} vertices, noise {sd / mm:.2f} mm, "
              f"{tilt:.2f} deg from the axis, offset {coef[2] / mm:+.2f} mm; cutting at {cut / mm:.2f} mm")
    t = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
    t = t.clip_plane(point=o3d.core.Tensor([0.0, 0.0, cut]), normal=o3d.core.Tensor([0.0, 0.0, 1.0]))
    mesh = t.to_legacy()
    mesh.remove_duplicated_vertices()
    mesh.remove_unreferenced_vertices()
    tri_cl, n_tri, _ = mesh.cluster_connected_triangles()
    tri_cl, n_tri = np.asarray(tri_cl), np.asarray(n_tri)
    keep_ids = np.where(n_tri >= max(min_piece, 0.01) * n_tri.max())[0]
    mesh.remove_triangles_by_mask(~np.isin(tri_cl, keep_ids))
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    return mesh


def render_views(mesh, size=340, views=((-90, 20, "front"), (0, 20, "side"), (90, 20, "back"), (-90, 80, "top"))):
    """Flat-shaded orthographic renders (painter's algorithm), side by side."""
    v = np.asarray(mesh.vertices)
    tri = np.asarray(mesh.triangles)
    col = np.asarray(mesh.vertex_colors)
    col = col if len(col) == len(v) else np.full((len(v), 3), 0.6)
    fc = col[tri].mean(axis=1)[:, ::-1]                      # face colour, BGR
    mid = (v.max(0) + v.min(0)) / 2
    ext = float((v.max(0) - v.min(0)).max()) * 0.55 + 1e-9
    tiles = []
    for az, el, name in views:
        a, e = np.radians(az), np.radians(el)
        look = -np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])   # camera looks along this
        right = normalize(np.cross(look, [0, 0, 1.0]))
        up = np.cross(right, look)
        p = v - mid
        xy = np.stack([p @ right, p @ up], axis=1)
        depth = p @ (-look)                                  # bigger = closer to the camera
        px = ((xy[:, 0] / ext + 1) * 0.5 * (size - 1))
        py = ((1 - (xy[:, 1] / ext + 1) * 0.5) * (size - 1))
        p0, p1, p2 = v[tri[:, 0]], v[tri[:, 1]], v[tri[:, 2]]
        fn = np.cross(p1 - p0, p2 - p0)
        fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
        lam = np.abs(fn @ (-look))
        shade = 0.35 + 0.65 * lam
        order = np.argsort(depth[tri].mean(axis=1))          # far first
        img = np.full((size, size, 3), 255, np.uint8)
        pts = np.stack([px, py], axis=1)
        for t in order:
            poly = np.round(pts[tri[t]]).astype(np.int32)
            cv2.fillConvexPoly(img, poly, tuple(int(255 * c * shade[t]) for c in fc[t]), cv2.LINE_AA)
        cv2.putText(img, name, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 80, 80), 1, cv2.LINE_AA)
        tiles.append(img)
    return np.hstack(tiles)


# ---------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scan", help="folder written by capture.py")
    ap.add_argument("--out", help="output folder (default: <scan>/recon)")
    ap.add_argument("--platter-px", type=int, nargs=2, metavar=("U", "V"), help="skip the click: bare platter pixel")
    ap.add_argument("--object-px", type=int, nargs=2, metavar=("U", "V"), help="skip the click: object centre pixel")
    ap.add_argument("--reselect", action="store_true", help="redo the two clicks")
    ap.add_argument("--radius", type=float, default=0.20, help="crop radius around the axis, metres (default 0.20)")
    ap.add_argument("--min-height", type=float, default=0.006, help="ignore everything lower than this above the platter, metres")
    ap.add_argument("--base", choices=["cut", "crop"], default="cut",
                    help="cut: fuse the platter too, find its plane and cut the object just above it (default); "
                         "crop: drop everything below --min-height (old behaviour, leaves a solid block at the bottom)")
    ap.add_argument("--base-cut", type=float, default=None,
                    help="height of the base cut above the fitted platter plane, mm (default: the TSDF truncation "
                         "distance, 3 mm, below which wall and platter blend; the walls are extended straight down from it)")
    ap.add_argument("--max-height", type=float, default=0.60, help="ignore everything higher than this, metres")
    ap.add_argument("--voxel", type=float, default=0.001,
                    help="TSDF voxel size, metres (default 1 mm; grows automatically for objects larger than ~25 cm)")
    ap.add_argument("--min-piece", type=float, default=0.01,
                    help="keep every separate mesh piece with at least this fraction of the largest piece's triangles (default 0.01)")
    ap.add_argument("--grazing", type=float, default=0.25,
                    help="drop pixels where the surface is seen at a glancing angle: |cos(angle between normal and ray)| "
                         "below this (default 0.25 = beyond ~75 degrees). They are noisy and bleed outward at silhouettes; "
                         "other poses see the same surface head-on. 0 = keep everything.")
    ap.add_argument("--frame-step", type=int, default=1, help="use every Nth frame only (for hold-out tests)")
    ap.add_argument("--frame-offset", type=int, default=0, help="first frame used when --frame-step > 1")
    ap.add_argument("--trunc", type=float, default=3.0,
                    help="TSDF truncation distance in voxels (default 2.5). Large values blur thin walls and erode edges "
                         "(5 voxels at 2 mm cost 1.4 mm RMS in simulation, 2.5 voxels at 1 mm cost 0.15 mm)")
    ap.add_argument("--smooth", type=int, default=0,
                    help="Taubin smoothing iterations (default 0 = off). Smoothing tends to create self-intersections, "
                         "so the mesh may then fail the watertight test.")
    ap.add_argument("--no-close", action="store_true", help="do not close the mesh (keep only the open scan surface)")
    ap.add_argument("--close", choices=["poisson", "patch"], default="poisson",
                    help="how to make the mesh watertight: poisson (default, always closed, ~0.1 mm extra rounding) or "
                         "patch (triangle-level hole filling, sharper but may fail)")
    ap.add_argument("--floor", type=float, default=8.0,
                    help="height of the floor of hidden cavities (e.g. inside a mug), mm; it cannot be seen, so it is a guess")
    ap.add_argument("--calib-points", type=int, default=1200, help="points per frame used for axis calibration")
    ap.add_argument("--reuse-axis", action="store_true", help="use the axis saved by a previous run (skips the slow calibration)")
    ap.add_argument("--diag", action="store_true", help="print registration residual versus angular separation")
    ap.add_argument("--no-calib", action="store_true", help="skip the axis refinement, use the clicked guess")
    ap.add_argument("--units", choices=["mm", "m"], default="mm")
    for k, v in dict(fx=525.0, fy=525.0, cx=319.5, cy=239.5).items():
        ap.add_argument(f"--{k}", type=float, default=None,
                        help=f"override intrinsic {k} (default: host/kinect_calib.json, else meta.json, else {v})")
    args = ap.parse_args()

    t0 = time.time()
    last = [t0]

    def lap(msg):
        now = time.time()
        print(f"   [{now - last[0]:5.1f} s] {msg}")
        last[0] = now

    scan = args.scan
    out = args.out or os.path.join(scan, "recon")
    os.makedirs(out, exist_ok=True)
    meta = json.load(open(os.path.join(scan, "meta.json")))
    sel_frames = list(range(args.frame_offset, len(meta["angles_deg"]), args.frame_step))
    thetas = np.radians(np.array(meta["angles_deg"], dtype=float))[sel_frames]
    nfr = len(thetas)

    K = dict(meta.get("intrinsics_assumed", {}))
    if os.path.exists(CALIB_PATH) and "sim" not in meta:      # calibrated values (markers.py --solve-fx --save)
        K.update({k: v for k, v in json.load(open(CALIB_PATH)).items() if k in ("fx", "fy", "cx", "cy")})
    for k in ("fx", "fy", "cx", "cy"):
        if getattr(args, k) is not None:
            K[k] = getattr(args, k)
    K.setdefault("width", 640)
    K.setdefault("height", 480)
    print(f"{nfr} frames, intrinsics fx={K['fx']} fy={K['fy']} cx={K['cx']} cy={K['cy']}")

    depths, colors = [], []
    for i in sel_frames:
        d = cv2.imread(os.path.join(scan, f"depth_{i:03d}.png"), cv2.IMREAD_UNCHANGED)
        depths.append(clean_depth(d))
        colors.append(cv2.imread(os.path.join(scan, f"color_{i:03d}.png")))
    pts_cam = [backproject(d, K) for d in depths]          # (P, valid) per frame
    lap('frames loaded')

    # ---- setup clicks
    setup_path = os.path.join(scan, "setup.json")
    if args.platter_px and args.object_px:
        setup = {"platter_px": args.platter_px, "object_px": args.object_px}
    elif os.path.exists(setup_path) and not args.reselect:
        setup = json.load(open(setup_path))
        print("using saved clicks from", setup_path)
    else:
        a, b = pick_points(colors[0])
        setup = {"platter_px": list(a), "object_px": list(b)}
    json.dump(setup, open(setup_path, "w"))

    P0, V0 = pts_cam[0]
    pl = point_at(P0, V0, *setup["platter_px"])

    # ---- platter plane from a small patch around the first click
    near = np.linalg.norm(P0 - pl, axis=-1) < 0.025
    patch = P0[near & V0]
    if len(patch) < 150:
        raise SystemExit(f"only {len(patch)} depth points near the platter click: pick a bigger bare area")
    n, inl = fit_plane(patch)
    print(f"platter plane: {len(inl)}/{len(patch)} inliers")
    if len(inl) < 0.5 * len(patch):
        print("   WARNING: low inlier share, the click may not be on a flat bare platter area")
    if n @ pl > 0:                                          # make the normal point towards the camera
        n = -n
    # The axis found from the marker sheet is a point ON the platter, so follow the camera ray to the plane: there
    # may be no depth at that pixel (dark, shiny or hollow object), and the object's surface would be the wrong point.
    if setup.get("source") == "markers":
        u, v = setup["object_px"]
        ray = np.array([(u - K["cx"]) / K["fx"], (v - K["cy"]) / K["fy"], 1.0])
        ob = ray * ((pl @ n) / (ray @ n))
    else:
        ob = point_at(P0, V0, *setup["object_px"])
    # axis starting guess: the object click projected onto the platter plane
    c0 = ob - ((ob - pl) @ n) * n

    # ---- refine the platter plane over the whole visible platter top
    rel = P0 - c0
    h0 = rel @ n
    lat0 = np.linalg.norm(rel - h0[..., None] * n, axis=-1)
    ring = V0 & (np.abs(h0) < 0.02) & (lat0 < args.radius)
    if ring.sum() > 500:
        n2, inl2 = fit_plane(P0[ring])
        if n2 @ n < 0:
            n2 = -n2
        if len(inl2) > 400 and np.degrees(np.arccos(np.clip(n2 @ n, -1, 1))) < 5:
            print(f"   plane refined on {len(inl2)} points, moved by {np.degrees(np.arccos(np.clip(n2 @ n, -1, 1))):.2f} deg")
            n = n2
            c0 = ob - ((ob - pl) @ n) * n
    tilt = np.degrees(np.arccos(abs(n[2]))) if n[2] != 0 else 90
    print(f"up direction in camera coords: {np.round(n, 3)}")

    # ---- axis calibration
    rng = np.random.default_rng(0)
    axis_path = os.path.join(out, "axis.json")
    saved_axis = next((p for p in (axis_path, os.path.join(scan, "recon", "axis.json")) if os.path.exists(p)), None)
    if args.reuse_axis and saved_axis:
        a = json.load(open(saved_axis))
        n_ax, c_ax, sign = np.array(a["n"]), np.array(a["c"]), int(a["sign"])
        rms0 = float("nan") if a.get("residual_mm_before") is None else a["residual_mm_before"] / 1000
        rms1 = float("nan") if a.get("residual_mm_after") is None else a["residual_mm_after"] / 1000
        print(f"reusing the saved axis from {saved_axis} (direction {sign:+d})")
    elif args.no_calib:
        sign = +1
        n_ax, c_ax = n, c0
        rms0 = rms1 = float("nan")
    else:
        print("collecting object points for calibration...")

        def collect(nn, cc):
            cl, nl = [], []
            for i in range(nfr):
                P, V = pts_cam[i]
                nrm, okn = depth_normals(P, V)
                m = crop_mask(P, V, nn, cc, args.radius, args.min_height, args.max_height) & okn
                pts, nr = make_cloud(P, nrm, m, voxel=0.002, max_points=args.calib_points * 4, rng=rng)
                cl.append(pts)
                nl.append(nr)
            return cl, nl

        clouds, norms = collect(n, c0)
        sizes = [len(c) for c in clouds]
        print(f"   points per frame: min {min(sizes)}, median {int(np.median(sizes))}, max {max(sizes)}")
        if min(sizes) < 100:
            raise SystemExit("some frames have almost no object points. Usually the Kinect cannot see the object: dark, "
                             "shiny, transparent or very thin things give no depth (give it a removable matte coating, e.g. "
                             "powder or matte spray, and rescan). Otherwise check --radius, --min-height and the clicks")
        offsets = [1, 3, 8] if nfr >= 24 else [1, max(1, nfr // 4)]
        print("calibrating the rotation axis (global search, then refinement)...")
        cal = Calibrator(clouds, norms, thetas, offsets)
        n_ax, c_ax, sign, rms1, frac, ratio = cal.run(n, c0)
        # second round: new crop around the refined axis, fine refinement only
        clouds, norms = collect(n_ax, c_ax)
        cal = Calibrator(clouds, norms, thetas, offsets)
        n_ax, c_ax, rms1, frac = cal.refine(n_ax, c_ax, sign)
        rms0 = float("nan")
        rms1 = rms1
        move = np.linalg.norm(c_ax - c0) * 1000
        print(f"   axis moved {move:.1f} mm from the click guess; surface agreement {rms1 * 1000:.2f} mm RMS "
              f"({100 * frac:.0f}% of points matched), direction {sign:+d} is {ratio:.1f}x better than {-sign:+d}")
        if ratio < 1.5:
            print("   WARNING: the rotation direction is not clear-cut; the object may be too symmetric or too flat")
        if args.diag:
            print("   diagnostic: registration residual by angular separation (flat = sensor noise, rising = pose/axis error)")
            for k in (1, 2, 4, 8, 16, 32):
                if k >= nfr:
                    continue
                corr = cal.correspondences(n_ax, c_ax, sign, [(i, (i + k) % nfr) for i in range(nfr)])
                r = cal.residuals(np.zeros(4), n_ax, c_ax, sign, corr)
                inl = np.abs(r) < 0.004
                print(f"      {k * 360.0 / 72:6.1f} deg apart: rms {1000 * np.sqrt(np.mean(r[inl] ** 2)):.2f} mm  "
                      f"median {1000 * np.median(r):+.2f}  matched {100 * inl.mean():.0f}% of {len(r)}")
    json.dump({"n": n_ax.tolist(), "c": c_ax.tolist(), "sign": sign,
               "residual_mm_before": None if rms0 != rms0 else rms0 * 1000,
               "residual_mm_after": None if rms1 != rms1 else rms1 * 1000,
               "intrinsics": {k: K[k] for k in ("fx", "fy", "cx", "cy")}}, open(axis_path, "w"), indent=2)

    # ---- crop every frame to the object and work out where the object is in frame-0 coordinates
    # (Open3D 0.20's ScalableTSDFVolume returns an empty mesh, so a UniformTSDFVolume is used,
    #  sized to the object's bounding box.)
    print("fusing...")
    r_obj = None
    if args.base == "cut":
        # footprint radius of the object, so only the platter right around it is fused (it is cut away later)
        lats = []
        for i in range(0, nfr, max(1, nfr // 12)):
            P, V = pts_cam[i]
            m = crop_mask(P, V, n_ax, c_ax, args.radius, args.min_height, args.max_height)
            rel = P[m] - c_ax
            h = rel @ n_ax
            lats.append(np.linalg.norm(rel - h[:, None] * n_ax, axis=1))
        r_obj = float(np.percentile(np.concatenate(lats), 99.5)) + 0.015
        print(f"   base: fusing the platter out to {1000 * r_obj:.0f} mm from the axis, to cut the object off it later")
    masked, poses = [], []
    lo = np.full(3, np.inf)
    hi = np.full(3, -np.inf)
    all_pts = []
    for i in range(nfr):
        P, V = pts_cam[i]
        m = crop_mask(P, V, n_ax, c_ax, args.radius, args.min_height, args.max_height)
        if r_obj is not None:
            m |= crop_mask(P, V, n_ax, c_ax, r_obj, -0.004, args.min_height + 0.001)
        if args.grazing > 0:
            nrm, okn = depth_normals(P, V)
            ray = P / np.maximum(np.linalg.norm(P, axis=-1, keepdims=True), 1e-9)
            m &= okn & (np.abs(np.sum(nrm * ray, axis=-1)) >= args.grazing)
        cnt, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        for k in range(1, cnt):                              # drop tiny speckles
            if stats[k, cv2.CC_STAT_AREA] < 150:
                m[lab == k] = False
        R = rodrigues(n_ax, sign * thetas[i])
        E = np.eye(4)
        E[:3, :3] = R
        E[:3, 3] = c_ax - R @ c_ax                           # world (frame 0) -> camera i
        masked.append(np.where(m, depths[i], 0).astype(np.uint16))
        poses.append(E)
        if m.any():
            pw = (P[m] - E[:3, 3]) @ R                       # back into frame 0 coordinates
            lo = np.minimum(lo, np.percentile(pw, 0.5, axis=0))
            hi = np.maximum(hi, np.percentile(pw, 99.5, axis=0))
            if i % 4 == 0:
                col = cv2.cvtColor(colors[i], cv2.COLOR_BGR2RGB)[m] / 255.0
                all_pts.append(np.hstack([pw, col]))
    if not np.isfinite(lo).all():
        raise SystemExit("nothing left after cropping: check --radius / --min-height / the clicks")
    margin = 0.03
    side = float((hi - lo).max()) + 2 * margin
    centre = (hi + lo) / 2
    res = int(np.ceil(side / args.voxel))
    if res > MAX_RES:
        print(f"   volume would be {res}^3 voxels; using {MAX_RES}^3 (voxel {1000 * side / MAX_RES:.2f} mm)")
        res = MAX_RES
    voxel = side / res
    print(f"   volume: cube of {side * 1000:.0f} mm, {res}^3 voxels of {voxel * 1000:.2f} mm")
    lap('cropped frames')
    intr = o3d.camera.PinholeCameraIntrinsic(K["width"], K["height"], K["fx"], K["fy"], K["cx"], K["cy"])
    vol = o3d.pipelines.integration.UniformTSDFVolume(
        length=side, resolution=res, sdf_trunc=args.trunc * voxel,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
        origin=centre - side / 2)
    for i in range(nfr):
        color = cv2.cvtColor(colors[i], cv2.COLOR_BGR2RGB)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(np.ascontiguousarray(color)), o3d.geometry.Image(masked[i]),
            depth_scale=1000.0, depth_trunc=3.0, convert_rgb_to_intensity=False)
        vol.integrate(rgbd, intr, poses[i])

    lap('integrated')
    mesh = vol.extract_triangle_mesh()
    lap('mesh extracted')
    print(f"raw mesh: {len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles")
    if len(mesh.triangles) == 0:
        raise SystemExit("empty mesh: check --radius / --min-height / the clicks")

    # keep the largest connected piece
    tri_cl, n_tri, _ = mesh.cluster_connected_triangles()
    tri_cl, n_tri = np.asarray(tri_cl), np.asarray(n_tri)
    keep_ids = np.where(n_tri >= args.min_piece * n_tri.max())[0]
    if len(keep_ids) > 1:
        print(f"   keeping {len(keep_ids)} separate pieces (sizes {sorted(n_tri[keep_ids].tolist(), reverse=True)})")
    mesh.remove_triangles_by_mask(~np.isin(tri_cl, keep_ids))
    mesh.remove_unreferenced_vertices()
    if args.smooth > 0:
        mesh = mesh.filter_smooth_taubin(number_of_iterations=args.smooth)
    mesh.compute_vertex_normals()

    lap('cleaned and smoothed')
    # ---- move into a Z-up frame, origin on the platter at the axis
    e1, _ = plane_basis(n_ax)
    xax = normalize(e1 - (e1 @ n_ax) * n_ax)
    yax = np.cross(n_ax, xax)
    M = np.vstack([xax, yax, n_ax])                          # rows: new x, y, z (up)
    scale = 1000.0 if args.units == "mm" else 1.0
    T = np.eye(4)
    T[:3, :3] = scale * M
    T[:3, 3] = -scale * (M @ c_ax)
    mesh.transform(T)
    if r_obj is not None:
        mesh = cut_base(mesh, scale, args.base_cut, args.min_piece, min_cut_mm=args.trunc * voxel * 1000,
                        fallback_mm=args.min_height * 1000)
    o3d.io.write_triangle_mesh(os.path.join(out, "mesh_open.stl"), mesh)       # the scanned surface only: use this for measuring
    if not args.no_close:
        print(f"closing the mesh ({args.close})...")
        unit_scale = 1.0 if args.units == "mm" else 0.001
        if args.close == "poisson":
            mm = o3d.geometry.TriangleMesh(mesh)
            if args.units == "m":
                mm.scale(1000.0, center=(0, 0, 0))
            mm = poisson_close(mm)
            if args.units == "m":
                mm.scale(0.001, center=(0, 0, 0))
            mesh = mm
        else:
            mesh = close_mesh(mesh, floor=args.floor, scale=unit_scale)
        mesh_report(mesh, unit_scale)
    pc = np.vstack(all_pts)
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pc[:, :3]))
    pcd.colors = o3d.utility.Vector3dVector(pc[:, 3:])
    pcd.transform(T)

    o3d.io.write_triangle_mesh(os.path.join(out, "mesh.ply"), mesh)
    o3d.io.write_triangle_mesh(os.path.join(out, "mesh.stl"), mesh)
    o3d.io.write_point_cloud(os.path.join(out, "points.ply"), pcd)

    v = np.asarray(mesh.vertices)
    lo, hi = v.min(0), v.max(0)
    print(f"mesh: {len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles, units {args.units}")
    print(f"size  x {hi[0] - lo[0]:.1f}  y {hi[1] - lo[1]:.1f}  z {hi[2] - lo[2]:.1f} {args.units} (z = height above platter)")
    print(f"watertight (closed and manifold): {is_closed(mesh)}")
    if args.smooth > 0 and not is_closed(mesh):
        print("   note: smoothing can create self-intersections; try --smooth 0 for a guaranteed clean mesh")

    lap('saved files')
    # ---- quick preview picture: shaded views of the mesh
    try:
        small = mesh.simplify_quadric_decimation(60000) if len(mesh.triangles) > 60000 else mesh   # keeps the painter's-algorithm preview quick
        cv2.imwrite(os.path.join(out, "preview.png"), render_views(small))
    except Exception as e:                                   # preview is optional
        print("preview skipped:", e)

    lap('preview rendered')
    print(f"done in {time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
