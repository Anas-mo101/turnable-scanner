"""Turntable calibration from the printed marker sheet (tools/make_markers.py).

    .venv/bin/python markers.py ../scans/NAME [--print-scale 1.01] [--write-axis]

For every frame the ArUco markers are found in the colour image, the sheet plane is fitted to the registered
depth around them, and each marker corner is placed in 3D by intersecting its pixel ray with that plane.
From all frames together:
  * up direction       = mean sheet normal
  * rotation axis      = common centre of the circles the marker centres travel on
  * rotation direction = sign of the measured angle versus the commanded angle
  * angle error        = measured platter angle per frame minus the commanded one (gear / backlash / slip)
  * scale              = marker size and ring radius measured in 3D versus the printed values
--solve-fx finds the focal length at which the measured ring radius equals the printed one; with --save it is
stored in host/kinect_calib.json, which reconstruct.py uses by default.  This is the scale calibration (do it once per Kinect; it is not per scan).

The marker axis is NOT used for fusion: markers are found in the colour image, and the Kinect's colour-to-depth
registration is off by a few pixels, which moved the axis about 6 mm in a test.  Use it as a cross-check only;
reconstruct.py's own object-based calibration is the accurate one.  --write-axis is kept for experiments.
"""
import argparse
import json
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from reconstruct import backproject, clean_depth, normalize, plane_basis  # noqa: E402

DICT = cv2.aruco.DICT_4X4_50


def sheet_geometry(disc=200.0, marker=35.0, count=6, print_scale=1.0):
    ring_r = disc / 2 - 8 - marker * math.sqrt(2) / 2
    return {"marker": marker * print_scale / 1000, "ring_r": ring_r * print_scale / 1000, "count": count}


def detect(gray):
    d = cv2.aruco.Dictionary_get(DICT)
    p = cv2.aruco.DetectorParameters_create()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    corners, ids, _ = cv2.aruco.detectMarkers(gray, d, parameters=p)
    if ids is None:
        return {}
    return {int(i): c[0].astype(np.float64) for i, c in zip(ids.ravel(), corners)}


def ray(K, uv):
    return normalize(np.array([(uv[0] - K["cx"]) / K["fx"], (uv[1] - K["cy"]) / K["fy"], 1.0]))


def frame_markers(color, depth, K):
    """3D corners (4x3, metres, camera frame) of every marker seen, plus the sheet normal (towards the camera)."""
    found = detect(cv2.cvtColor(color, cv2.COLOR_BGR2GRAY))
    if not found:
        return {}, None
    P, V = backproject(clean_depth(depth), K)
    mask = np.zeros(depth.shape, np.uint8)
    for c in found.values():
        cv2.fillConvexPoly(mask, c.astype(np.int32), 1)
    mask = cv2.dilate(mask, np.ones((9, 9), np.uint8)).astype(bool) & V   # marker + its white margin
    pts = P[mask]
    if len(pts) < 200:
        return {}, None
    # robust plane through the sheet points
    keep = np.ones(len(pts), bool)
    for _ in range(5):
        c0 = pts[keep].mean(0)
        n = np.linalg.svd(pts[keep] - c0, full_matrices=False)[2][2]
        r = (pts - c0) @ n
        keep = np.abs(r) < max(0.0015, 2.5 * np.std(r[keep]))
    if n @ c0 > 0:
        n = -n
    out = {}
    for i, c in found.items():
        X = []
        for uv in c:
            d = ray(K, uv)
            t = (c0 @ n) / (d @ n)
            X.append(d * t)
        out[i] = np.array(X)
    return out, (n, c0)


def project(K, X):
    return np.array([K["fx"] * X[0] / X[2] + K["cx"], K["fy"] * X[1] / X[2] + K["cy"]])


def auto_setup(scan, print_scale=1.0, disc=200.0, marker=35.0, count=6, fx=None):
    """The two setup clicks of reconstruct.py, found from the marker sheet instead of by hand.

    object click  = the ring centre (the turntable axis) seen in frame 0
    platter click = bare paper at ring radius, halfway between the two markers nearest the camera
    Returns {"platter_px": [u, v], "object_px": [u, v]} or raises SystemExit if the sheet is not seen.
    """
    r = analyse(scan, print_scale, disc, marker, count, quiet=True, fx=fx)
    K, e1, e2, n, cxy = r["K"], r["e1"], r["e2"], r["n"], r["cxy"]
    h0 = r["c"] @ n
    to3 = lambda xy: xy[0] * e1 + xy[1] * e2 + h0 * n
    obj = project(K, r["c"])
    dep = cv2.imread(os.path.join(scan, "depth_000.png"), cv2.IMREAD_UNCHANGED)
    # marker angles in frame 0 (or the first frame with markers), sorted around the ring
    f0 = next(f for f, m in enumerate(r["per"]) if len(m) >= 2)
    angs = sorted(math.atan2((C.mean(0) @ e2) - cxy[1], (C.mean(0) @ e1) - cxy[0]) for C in r["per"][f0].values())
    cands = []
    for a0, a1 in zip(angs, angs[1:] + [angs[0] + 2 * math.pi]):
        if a1 - a0 > 1.5 * 2 * math.pi / count:                       # a hidden marker in between: gap too wide to trust
            continue
        am = 0.5 * (a0 + a1)
        X = to3(cxy + r["ring"] * np.array([math.cos(am), math.sin(am)]))
        uv = project(K, X)
        u, v = int(round(uv[0])), int(round(uv[1]))
        if 4 <= u < dep.shape[1] - 4 and 4 <= v < dep.shape[0] - 4 and np.count_nonzero(dep[v - 4:v + 5, u - 4:u + 5]) > 60:
            cands.append((X[2], u, v))                                   # nearest to the camera first
    if not cands:
        raise SystemExit("auto setup: no bare paper with depth found between the markers; click by hand (--reselect)")
    _, u, v = min(cands)
    return {"platter_px": [u, v], "object_px": [int(round(obj[0])), int(round(obj[1]))], "source": "markers"}


def rot2(a):
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def analyse(scan, print_scale=1.0, disc=200.0, marker=35.0, count=6, quiet=False, fx=None, fy=None):
    meta = json.load(open(os.path.join(scan, "meta.json")))
    K = dict(meta["intrinsics_assumed"])
    if fx:
        K["fx"] = fx
    if fy or fx:
        K["fy"] = fy or fx
    th = np.radians(meta["angles_deg"])
    geo = sheet_geometry(disc, marker, count, print_scale)
    say = (lambda *a: None) if quiet else print

    per = []            # per frame: {id: corners3d}
    normals = []
    for i in range(len(th)):
        col = cv2.imread(os.path.join(scan, f"color_{i:03d}.png"))
        dep = cv2.imread(os.path.join(scan, f"depth_{i:03d}.png"), cv2.IMREAD_UNCHANGED)
        m, pl = frame_markers(col, dep, K)
        per.append(m)
        if pl is not None:
            normals.append(pl[0])
    seen = [len(m) for m in per]
    say(f"markers seen per frame: min {min(seen)}, median {int(np.median(seen))}, max {max(seen)} "
        f"({sum(s > 0 for s in seen)}/{len(seen)} frames)")
    if sum(s >= 2 for s in seen) < len(seen) // 2 or np.median(seen) < 3:
        raise SystemExit(f"too few markers found (median {int(np.median(seen))} per frame, 3 or more needed): check "
                         f"lighting and focus, that the whole sheet is in view, and that the camera is not too far "
                         f"(aim for 500-600 mm from the platter; the markers get too small beyond about 700 mm)")

    n = normalize(np.mean(normals, axis=0))
    e1, e2 = plane_basis(n)
    if np.cross(e1, e2) @ n < 0:                     # right-handed about n, so measured angles follow rodrigues(n, +a)
        e2 = -e2

    # all marker centres, as 2D points in the sheet plane plus height along n
    obs = []            # (frame, id, xy, h)
    sizes = []
    for f, m in enumerate(per):
        for i, C in m.items():
            ctr = C.mean(0)
            obs.append((f, i, np.array([ctr @ e1, ctr @ e2]), ctr @ n))
            sizes += [np.linalg.norm(C[k] - C[(k + 1) % 4]) for k in range(4)]
    ids = sorted({o[1] for o in obs})

    # common circle centre, one radius per marker id (linear least squares on |p|^2 - 2 p.c = r^2 - |c|^2)
    A, b = [], []
    col_of = {i: k for k, i in enumerate(ids)}
    for f, i, xy, h in obs:
        row = np.zeros(2 + len(ids))
        row[:2] = 2 * xy
        row[2 + col_of[i]] = 1
        A.append(row)
        b.append(xy @ xy)
    x = np.linalg.lstsq(np.array(A), np.array(b), rcond=None)[0]
    cxy = x[:2]
    radii = {i: math.sqrt(x[2 + col_of[i]] + cxy @ cxy) for i in ids}
    circ_res = [np.linalg.norm(xy - cxy) - radii[i] for f, i, xy, h in obs]
    h0 = np.median([o[3] for o in obs])
    c3 = cxy[0] * e1 + cxy[1] * e2 + h0 * n          # axis point on the sheet plane

    # measured platter angle per frame: 2D rotation (about the centre) that maps the reference markers onto this frame
    ref_f = int(np.argmax([len(m) for m in per[:6]]))     # an early frame with many markers
    ang = {i: math.atan2(*(xy - cxy)[::-1]) for f, i, xy, h in obs if f == ref_f}
    meas = np.full(len(th), np.nan)
    for f in range(len(th)):
        d = [math.atan2(*(xy - cxy)[::-1]) - ang[i] for ff, i, xy, h in obs if ff == f and i in ang]
        if d:
            meas[f] = math.atan2(np.mean(np.sin(d)), np.mean(np.cos(d)))
    # unwrap and compare with the commanded angles
    ok = ~np.isnan(meas)
    mu = np.unwrap(meas[ok])
    cmd = th[ok] - th[ref_f]
    slope = np.polyfit(cmd, mu, 1)[0]
    sign = 1 if slope > 0 else -1
    err = mu - sign * cmd
    err -= np.median(err)
    say(f"rotation direction {sign:+d} (measured/commanded slope {slope:+.4f})")
    say(f"angle error vs commanded: rms {np.degrees(np.sqrt(np.mean(err ** 2))):.3f} deg, "
        f"max {np.degrees(np.max(np.abs(err))):.3f} deg, total-turn scale {abs(slope):.4f}")
    say(f"   ({np.degrees(np.sqrt(np.mean(err ** 2))) * math.pi / 180 * 50:.2f} mm at 50 mm from the axis)")
    say(f"marker centres on their circles: rms {1000 * np.sqrt(np.mean(np.square(circ_res))):.2f} mm "
        f"(wobble + detection noise)")
    hs = np.array([o[3] for o in obs])
    say(f"marker heights along the axis: spread {1000 * np.std(hs):.2f} mm rms (platter wobble / sheet flatness)")

    ring_meas = np.median(list(radii.values()))
    size_meas = np.median(sizes)
    k_ring = geo["ring_r"] / ring_meas
    if abs(k_ring - 1) > 0.25 or np.degrees(np.sqrt(np.mean(err ** 2))) > 10:
        raise SystemExit(f"the marker fit makes no sense (ring radius {1000 * ring_meas:.0f} mm against "
                         f"{1000 * geo['ring_r']:.0f} mm printed, angle error {np.degrees(np.sqrt(np.mean(err ** 2))):.0f} deg): "
                         f"markers were mis-detected; check the view, the camera distance and the print scale")
    k_size = geo["marker"] / size_meas
    say(f"scale: ring radius {1000 * ring_meas:.2f} mm (printed {1000 * geo['ring_r']:.2f}) -> factor {k_ring:.4f}; "
        f"marker side {1000 * size_meas:.2f} mm (printed {1000 * geo['marker']:.2f}) -> factor {k_size:.4f}")
    tilt = math.degrees(math.acos(abs(n @ np.array([0, 0, -1.0]))))
    return {"per": per, "K": K, "e1": e1, "e2": e2, "cxy": cxy, "ring": float(ring_meas),
            "n": n, "c": c3, "sign": sign, "angle_err_deg": np.degrees(err), "scale_ring": k_ring,
            "scale_marker": k_size, "radii": radii, "tilt_deg": tilt, "circle_rms_mm": 1000 * np.sqrt(np.mean(np.square(circ_res)))}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scan")
    ap.add_argument("--print-scale", type=float, default=1.0, help="measured / nominal length of the printed 100 mm bar")
    ap.add_argument("--disc", type=float, default=200.0)
    ap.add_argument("--marker", type=float, default=35.0)
    ap.add_argument("--count", type=int, default=6)
    ap.add_argument("--fx", type=float)
    ap.add_argument("--fy", type=float)
    ap.add_argument("--solve-fx", action="store_true", help="find the fx that makes the ring radius match the print")
    ap.add_argument("--save", action="store_true", help="with --solve-fx: store fx/fy in host/kinect_calib.json")
    ap.add_argument("--auto-setup", action="store_true",
                    help="write <scan>/setup.json (the two reconstruct.py clicks) from the markers, then stop")
    ap.add_argument("--write-axis", action="store_true", help="save recon/axis.json for reconstruct.py --reuse-axis")
    a = ap.parse_args()
    if a.auto_setup:
        st = auto_setup(a.scan, a.print_scale, a.disc, a.marker, a.count, fx=a.fx)
        json.dump(st, open(os.path.join(a.scan, "setup.json"), "w"))
        print(f"setup from markers: platter {st['platter_px']}, axis {st['object_px']}")
        sys.exit(0)
    if a.solve_fx:
        f0 = a.fx or 525.0
        k0 = analyse(a.scan, a.print_scale, a.disc, a.marker, a.count, quiet=True, fx=f0)["scale_ring"]
        f1 = f0 / k0
        for _ in range(4):                                   # secant iterations on scale_ring(fx) = 1
            k1 = analyse(a.scan, a.print_scale, a.disc, a.marker, a.count, quiet=True, fx=f1)["scale_ring"]
            if abs(k1 - 1) < 2e-4 or k1 == k0:
                break
            f0, k0, f1 = f1, k1, f1 + (1 - k1) * (f1 - f0) / (k1 - k0)
        print(f"solved fx = fy = {f1:.1f}  (ring scale factor {k1:.4f}); use: reconstruct.py ... --fx {f1:.1f} --fy {f1:.1f}")
        a.fx = f1
        if a.save:
            from reconstruct import CALIB_PATH
            json.dump({"fx": round(f1, 1), "fy": round(f1, 1), "cx": 319.5, "cy": 239.5,
                       "source": f"markers.py --solve-fx on {os.path.basename(os.path.normpath(a.scan))}, "
                                 f"print scale {a.print_scale}"}, open(CALIB_PATH, "w"), indent=2)
            print("saved", CALIB_PATH)
    r = analyse(a.scan, a.print_scale, a.disc, a.marker, a.count, fx=a.fx, fy=a.fy)
    if a.write_axis:
        out = os.path.join(a.scan, "recon")
        os.makedirs(out, exist_ok=True)
        json.dump({"n": r["n"].tolist(), "c": r["c"].tolist(), "sign": r["sign"], "source": "markers",
                   "residual_mm_before": None, "residual_mm_after": None,
                   "scale_ring": r["scale_ring"], "scale_marker": r["scale_marker"], "fx": a.fx, "fy": a.fy or a.fx},
                  open(os.path.join(out, "axis.json"), "w"), indent=2)
        print("wrote", os.path.join(out, "axis.json"))
