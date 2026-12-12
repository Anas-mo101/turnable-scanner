"""Synthetic turntable scan with KNOWN ground truth, for measuring the accuracy of the pipeline.

Renders depth images of a test part sitting on the platter, the way a Kinect v1 would see them
(11-bit disparity quantisation, temporal flicker, frame averaging, grazing-angle dropout), and writes
a folder that reconstruct.py can read.  evaluate.py then compares the result with the true part.

    .venv/bin/python tools/sim_scan.py scans/sim_a --dist 0.65 --poses 72 --avg 30
"""
import argparse
import json
import os

import cv2
import numpy as np
import open3d as o3d

# Kinect v1 raw disparity -> metres (Burrus' calibration): z = 1 / (C1 * d + C0)
C1, C0 = -0.0030711016, 3.3309495161


def box(x0, x1, y0, y1, z0, z1):
    m = o3d.geometry.TriangleMesh.create_box(x1 - x0, y1 - y0, z1 - z0)
    m.translate((x0, y0, z0))
    return m


def cyl(cx, cy, r, z0, z1, res=180):
    m = o3d.geometry.TriangleMesh.create_cylinder(r, z1 - z0, resolution=res, split=4)
    m.translate((cx, cy, (z0 + z1) / 2))
    return m


def test_part(pocket=False):
    """Reverse-engineering style part, millimetres, Z up, sitting on z=0.
    Features to measure: slot width 12, boss diameter 24, fin thickness 2, overall 70 x 44 x 45.
    pocket=True: block B also has a 14 x 14 mm pocket, 8 mm deep, open at the bottom (only visible when the
    part is flipped over)."""
    if pocket:
        block_b = [box(6, 35, -22, 22, 8, 25), box(6, 35, -22, -7, 0, 8), box(6, 35, 7, 22, 0, 8),
                   box(6, 14, -7, 7, 0, 8), box(28, 35, -7, 7, 0, 8)]
    else:
        block_b = [box(6, 35, -22, 22, 0, 25)]       # block B  (slot between A and B is 12 mm wide)
    parts = [
        box(-35, -6, -22, 22, 0, 25),        # block A
        *block_b,
        box(-6, 6, 14, 22, 0, 25),           # back wall joining A and B (the slot is a notch open to the front)
        cyl(20, 0, 12, 25, 40),              # boss, diameter 24
        box(-35, -33, -22, 22, 25, 45),      # thin fin, 2 mm
    ]
    m = parts[0]
    for p in parts[1:]:
        m += p
    return m


def platter(radius=100.0, thick=10.0):
    return cyl(0, 0, radius, -thick, 0.0, res=200)


def camera_frame(elev_deg):
    """World (X right, Y, Z up) basis expressed in camera coordinates (x right, y down, z forward)."""
    e = np.radians(elev_deg)
    ez = np.array([0.0, -np.cos(e), -np.sin(e)])         # up
    ex = np.array([1.0, 0.0, 0.0])
    ey = np.cross(ez, ex)
    return ex, ey, ez


def render(scene, K, W, H):
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    d = np.dstack([(u - K["cx"]) / K["fx"], (v - K["cy"]) / K["fy"], np.ones((H, W))])
    nrm = np.linalg.norm(d, axis=-1, keepdims=True)
    dirs = d / nrm
    rays = np.concatenate([np.zeros_like(dirs), dirs], axis=-1).astype(np.float32)
    ans = scene.cast_rays(o3d.core.Tensor(rays))
    t = ans["t_hit"].numpy()
    n = ans["primitive_normals"].numpy()
    z = t * dirs[..., 2]
    cosang = np.abs(np.sum(n * dirs, axis=-1))
    z[~np.isfinite(z)] = 0
    return z, cosang


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--dist", type=float, default=0.65, help="camera to platter centre, metres")
    ap.add_argument("--elev", type=float, default=35.0, help="camera elevation above the platter plane, degrees")
    ap.add_argument("--poses", type=int, default=72)
    ap.add_argument("--avg", type=int, default=30, help="frames averaged per pose")
    ap.add_argument("--noise", type=float, default=0.25, help="disparity flicker sigma, in raw units (0 = none)")
    ap.add_argument("--fx", type=float, default=525.0, help="intrinsics used for RENDERING (truth)")
    ap.add_argument("--assume-fx", type=float, default=None, help="intrinsics written to meta.json (default = truth)")
    ap.add_argument("--axis-offset", type=float, nargs=2, default=(0.0, 0.0), help="true axis offset from the part origin, mm (x y)")
    ap.add_argument("--angle-jitter", type=float, default=0.0, help="random turntable angle error per pose, degrees (1 sigma)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--pocket", action="store_true", help="part with a pocket in its underside")
    ap.add_argument("--flip", action="store_true", help="part lying upside down (rotated 180 deg about X)")
    ap.add_argument("--side", action="store_true", help="part lying on its side (rotated 90 deg about X)")
    ap.add_argument("--yaw", type=float, default=0.0, help="part rotated by this many degrees about the axis at angle 0")
    ap.add_argument("--part", help="scan this STL (mm, standing on z=0, centred) instead of the built-in test part")
    ap.add_argument("--part-scale", type=float, nargs=2, default=(1.0, 1.0), help="scale the part horizontally / vertically")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)
    W, H = 640, 480
    K = dict(fx=args.fx, fy=args.fx, cx=319.5, cy=239.5)
    ex, ey, ez = camera_frame(args.elev)
    C = np.array([0.0, 0.0, args.dist])
    Rwc = np.stack([ex, ey, ez], axis=1)                  # world -> camera rotation (columns)

    part = o3d.io.read_triangle_mesh(args.part) if args.part else test_part(args.pocket)
    hs, vs = args.part_scale
    part.vertices = o3d.utility.Vector3dVector(np.asarray(part.vertices) * [hs, hs, vs])
    solid = np.array([-20.0, 0.0, 12.0])                  # a point inside block A, followed through the moves below (setup click)
    if args.flip:
        part.rotate(np.diag([1.0, -1.0, -1.0]), center=(0, 0, 0))
        solid = np.diag([1.0, -1.0, -1.0]) @ solid
    if args.side:
        Rs = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])
        part.rotate(Rs, center=(0, 0, 0))
        solid = Rs @ solid
    if args.yaw:
        a0 = np.radians(args.yaw)
        Ry0 = np.array([[np.cos(a0), -np.sin(a0), 0], [np.sin(a0), np.cos(a0), 0], [0, 0, 1]])
        part.rotate(Ry0, center=(0, 0, 0))
        solid = Ry0 @ solid
    drop = -np.asarray(part.vertices)[:, 2].min()
    part.translate((0, 0, drop))                          # resting on the platter
    solid[2] += drop
    plat = platter()
    angles = np.arange(args.poses) * 360.0 / args.poses
    true_angles = angles + rng.normal(0, args.angle_jitter, args.poses)
    ox, oy = args.axis_offset
    for i, th in enumerate(true_angles):
        a = np.radians(th)
        Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        mp = o3d.geometry.TriangleMesh(part)
        mp.translate((-ox, -oy, 0))                      # part origin vs axis
        mp.rotate(Rz, center=(0, 0, 0))
        both = mp + plat
        both.vertices = o3d.utility.Vector3dVector(np.asarray(both.vertices) / 1000.0)
        both.transform(np.block([[Rwc, C[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]]))
        sc = o3d.t.geometry.RaycastingScene()
        sc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(both))
        z, cosang = render(sc, K, W, H)
        ok = (z > 0.4) & (cosang > 0.12)
        dtrue = np.where(ok, (1.0 / np.maximum(z, 1e-6) - C0) / C1, 0)
        acc = np.zeros((H, W)); cnt = np.zeros((H, W))
        for _ in range(args.avg):
            d = np.round(dtrue + rng.normal(0, args.noise, dtrue.shape)) if args.noise > 0 else np.round(dtrue)
            zz = 1.0 / (C1 * d + C0)
            good = ok & (zz > 0.4) & (zz < 4.0)
            acc += np.where(good, zz, 0); cnt += good
        zm = np.where(cnt >= 0.5 * args.avg, acc / np.maximum(cnt, 1), 0)
        cv2.imwrite(os.path.join(args.out, f"depth_{i:03d}.png"), np.round(zm * 1000).astype(np.uint16))
        cv2.imwrite(os.path.join(args.out, f"color_{i:03d}.png"), np.full((H, W, 3), 128, np.uint8))
        if i == 0:
            # setup clicks: a bare platter spot near the camera side, and the part centre
            def proj(p_world):
                pc = C + Rwc @ np.asarray(p_world) / 1000.0
                return [int(round(K["fx"] * pc[0] / pc[2] + K["cx"])), int(round(K["fy"] * pc[1] / pc[2] + K["cy"]))]
            cand = [proj((0, 75, 0)), proj((0, -75, 0))]
            plat_px = max(cand, key=lambda p: p[1] if False else 0)
            # choose the candidate that has valid depth with a wide planar neighbourhood
            for c, pw in zip(cand, [(0, 75, 0), (0, -75, 0)]):
                zexp = (C + Rwc @ np.asarray(pw) / 1000.0)[2]          # where the bare platter should be
                win = zm[c[1] - 8:c[1] + 9, c[0] - 8:c[0] + 9]
                if (win > 0).mean() > 0.95 and abs(np.median(win) - zexp) < 0.004:   # not hidden behind the part
                    plat_px = c
                    break
            clicks = {"platter_px": plat_px, "object_px": proj(solid if (args.flip or args.yaw or args.side) else (0, 0, 15))}
            if args.part:                                    # any shape: give the axis itself, like the marker setup
                clicks.update(object_px=proj((0, 0, 0)), source="markers")
            json.dump(clicks, open(os.path.join(args.out, "setup.json"), "w"))
    fa = args.assume_fx or args.fx
    meta = {"angles_deg": angles.tolist(),
            "intrinsics_assumed": {"fx": fa, "fy": fa, "cx": 319.5, "cy": 239.5, "width": W, "height": H},
            "sim": {"pocket": args.pocket, "flip": args.flip, "side": args.side, "yaw": args.yaw, "dist": args.dist, "elev": args.elev, "axis_offset_mm": [ox, oy], "true_fx": args.fx,
                    "cam_basis": [ex.tolist(), ey.tolist(), ez.tolist()], "C": C.tolist()}}
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"))
    # the TRUE axis, in reconstruct.py's axis.json format, for "perfect calibration" experiments
    os.makedirs(os.path.join(args.out, "recon_truth"), exist_ok=True)
    json.dump({"n": ez.tolist(), "c": C.tolist(), "sign": 1, "residual_mm_before": 0.0, "residual_mm_after": 0.0},
              open(os.path.join(args.out, "recon_truth", "axis.json"), "w"))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
