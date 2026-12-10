"""Quick accuracy check on a scanned mug-like (roughly cylindrical) object, no ground truth needed:
slice the body at several heights, fit a circle to each slice, report diameter and radial scatter (roughness).

    .venv/bin/python tools/mugmetrics.py scans/mug_base/r1/mesh.ply [--true-d 103 --true-h 91.5]
"""
import argparse
import numpy as np
import open3d as o3d


def circle_fit(xy):
    A = np.c_[2 * xy, np.ones(len(xy))]
    s = np.linalg.lstsq(A, (xy ** 2).sum(1), rcond=None)[0]
    return s[:2], np.sqrt(s[2] + s[0] ** 2 + s[1] ** 2)


def metrics(path, true_d=103.0, true_h=91.5, quiet=False):
    m = o3d.io.read_triangle_mesh(path)
    v = np.asarray(m.vertices)
    h = v[:, 2].max()
    rows = []
    for z in np.linspace(20, min(h - 8, 80), 7):
        s = v[np.abs(v[:, 2] - z) < 1.0]
        if len(s) < 40:
            continue
        c, r = circle_fit(s[:, :2])
        # robust: refit on points close to the first fit's radius (drops the handle and the inner wall)
        for _ in range(3):
            rad = np.hypot(s[:, 0] - c[0], s[:, 1] - c[1])
            keep = np.abs(rad - r) < 4.0
            if keep.sum() < 30:
                break
            c, r = circle_fit(s[keep, :2])
        rad = np.hypot(s[:, 0] - c[0], s[:, 1] - c[1])
        keep = np.abs(rad - r) < 4.0
        rows.append((z, 2 * r, float(np.std(rad[keep] - r)), int(keep.sum())))
    d = np.array([r[1] for r in rows]); sd = np.array([r[2] for r in rows])
    res = {"diam": float(d.mean()), "diam_min": float(d.min()), "diam_max": float(d.max()), "rough": float(sd.mean()),
           "height": float(h), "bbox": (v.max(0) - v.min(0)).round(1).tolist()}
    if not quiet:
        for z, dd, s_, k in rows:
            print(f"   z {z:5.1f}: diameter {dd:6.2f} mm  scatter {s_:.2f} mm  ({k} pts)")
        print(f"diameter {res['diam']:.2f} mm (true {true_d})  roughness {res['rough']:.2f} mm RMS  height {h:.1f} (true {true_h}, minus the cropped base)  bbox {res['bbox']}")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mesh")
    ap.add_argument("--true-d", type=float, default=103.0)
    ap.add_argument("--true-h", type=float, default=91.5)
    a = ap.parse_args()
    metrics(a.mesh, a.true_d, a.true_h)
