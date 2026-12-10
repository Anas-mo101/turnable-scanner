"""Ground-truth-free accuracy test: how well does a mesh predict depth frames it was NOT built from?

    .venv/bin/python tools/holdout.py scans/mug_base --recon scans/mug_base/h0 --frames odd

Build the mesh from the even frames first (reconstruct.py --frame-step 2 --frame-offset 0 ...), then this
script ray-casts the mesh into every odd frame and compares the predicted depth with the measured one on the
object pixels.  Reported (mm):
  rms     RMS of the residuals smaller than 6 mm   (noise + registration + calibration + smoothing error)
  mad     median absolute residual                  (robust version of the same)
  bias    median signed residual, measured - predicted (positive = the mesh is too close = object eroded)
  miss    % of measured object pixels the mesh does not explain (no hit or residual > 6 mm: lost detail)
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import open3d as o3d

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "host"))
from reconstruct import backproject, crop_mask, plane_basis, rodrigues, normalize  # noqa: E402


def holdout(scan, recon, frames="odd", radius=0.2, hmin=0.006, hmax=0.6, quiet=False, max_frames=12, save_img=None):
    meta = json.load(open(os.path.join(scan, "meta.json")))
    K = meta["intrinsics_assumed"]
    th = np.radians(meta["angles_deg"])
    ax = json.load(open(os.path.join(recon, "axis.json")))
    K = dict(K, **ax.get("intrinsics", {}))                    # the intrinsics the mesh was built with
    n, c, sign = np.array(ax["n"]), np.array(ax["c"]), int(ax["sign"])
    mesh = o3d.io.read_triangle_mesh(os.path.join(recon, "mesh.ply"))
    e1, _ = plane_basis(n)
    xax = normalize(e1 - (e1 @ n) * n)
    yax = np.cross(n, xax)
    M = np.vstack([xax, yax, n])
    v = np.asarray(mesh.vertices)
    p0 = (v / 1000.0) @ M + c                                  # mesh in camera-0 coordinates (metres)
    idx = [i for i in range(len(th)) if (i % 2 == 1) == (frames == "odd")]
    idx = idx[:: max(1, len(idx) // max_frames)]
    H, W = K["height"], K["width"]
    u, vv = np.meshgrid(np.arange(W), np.arange(H))
    d = np.dstack([(u - K["cx"]) / K["fx"], (vv - K["cy"]) / K["fy"], np.ones((H, W))])
    dirs = (d / np.linalg.norm(d, axis=-1, keepdims=True)).astype(np.float32)
    rays = o3d.core.Tensor(np.concatenate([np.zeros_like(dirs), dirs], -1))
    res_all, miss, tot, hole = [], 0, 0, 0
    for i in idx:
        R = rodrigues(n, sign * th[i])
        pi = (p0 - c) @ R.T + c
        m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(pi), mesh.triangles)
        sc = o3d.t.geometry.RaycastingScene()
        sc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(m))
        t = sc.cast_rays(rays)["t_hit"].numpy()
        zpred = np.where(np.isfinite(t), t * dirs[..., 2], 0)
        dm = cv2.imread(os.path.join(scan, f"depth_{i:03d}.png"), cv2.IMREAD_UNCHANGED)
        P, V = backproject(dm, K)
        mask = crop_mask(P, V, n, c, radius, hmin, hmax)
        z = dm.astype(np.float64) / 1000.0
        both = mask & (zpred > 0)
        r = (z - zpred)[both] * 1000.0
        res_all.append(r)
        if save_img and i == idx[len(idx) // 3]:
            rr = np.clip((z - zpred) * 1000.0, -6, 6)
            img = np.full((H, W, 3), 255, np.uint8)
            img[mask & (zpred == 0)] = (0, 0, 255)                         # measured, mesh has nothing there: red
            ok = both
            img[ok] = cv2.applyColorMap(((rr[ok] + 6) / 12 * 255).astype(np.uint8)[:, None], cv2.COLORMAP_JET)[:, 0]
            img[(zpred > 0) & ~mask & (dm == 0)] = (200, 200, 200)
            cv2.imwrite(save_img, np.hstack([img, cv2.applyColorMap(np.clip(dm / 4, 0, 255).astype(np.uint8), cv2.COLORMAP_BONE)]))
        tot += int(mask.sum())
        miss += int(mask.sum() - (both & (np.abs(z - zpred) < 0.006)).sum())
    r = np.concatenate(res_all)
    inl = np.abs(r) < 6.0
    out = {"rms": float(np.sqrt(np.mean(r[inl] ** 2))), "mad": float(np.median(np.abs(r))),
           "bias": float(np.median(r)), "miss": 100.0 * miss / max(tot, 1), "frames": len(idx)}
    if not quiet:
        print(f"held-out frames {out['frames']}: rms {out['rms']:.2f} mm  mad {out['mad']:.2f}  bias {out['bias']:+.2f}  miss {out['miss']:.1f}%")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("scan")
    ap.add_argument("--recon", required=True)
    ap.add_argument("--frames", choices=["odd", "even"], default="odd")
    a = ap.parse_args()
    holdout(a.scan, a.recon, a.frames)
