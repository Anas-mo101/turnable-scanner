"""Turntable + Kinect v1 capture.

For each pose: rotate, wait for DONE (move + settle), grab N depth frames and
average them per pixel (invalid pixels ignored), grab one colour frame, save.

Output folder:
    depth_000.png ...   16-bit PNG, millimetres, registered to the colour image (0 = no data)
    color_000.png ...   8-bit BGR
    meta.json           angles, step, frame counts, assumed intrinsics

Run:
    python3 capture.py --port /dev/ttyUSB0 --out scans/mug --poses 48 --avg 10

Put the platter on its start mark BEFORE running: the start pose is angle 0.
"""
import argparse
import json
import os
import time

import cv2
import numpy as np

import freenect
from turntable import Turntable


def grab_averaged_depth(n, min_valid_frac=0.5, max_std_mm=8.0):
    """Mean of n depth frames (mm) per pixel, ignoring zeros and unstable pixels."""
    frames = []
    for _ in range(n):
        d, _ts = freenect.sync_get_depth(0, freenect.DEPTH_REGISTERED)
        frames.append(d.astype(np.float32))
    stack = np.stack(frames)                       # n x H x W
    valid = stack > 0
    cnt = valid.sum(axis=0)
    mean = np.where(cnt > 0, (stack * valid).sum(axis=0) / np.maximum(cnt, 1), 0)
    var = np.where(cnt > 1, (((stack - mean) ** 2) * valid).sum(axis=0) / np.maximum(cnt, 1), 0)
    keep = (cnt >= max(1, int(n * min_valid_frac))) & (np.sqrt(var) <= max_std_mm)
    return np.where(keep, mean, 0).round().astype(np.uint16)


def grab_color():
    rgb, _ts = freenect.sync_get_video()
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--poses", type=int, default=48, help="poses per full turn")
    ap.add_argument("--avg", type=int, default=10, help="depth frames averaged per pose")
    ap.add_argument("--settle", type=int, default=500, help="ms to wait after each move")
    ap.add_argument("--speed", type=float, default=15.0, help="platter deg/s")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    step_deg = 360.0 / args.poses

    # Kinect needs a moment, and the first frames are often stale.
    for _ in range(5):
        freenect.sync_get_depth(0, freenect.DEPTH_REGISTERED)
        freenect.sync_get_video()

    with Turntable(args.port) as tt:
        tt.speed(args.speed)
        tt.settle(args.settle)
        angles = []
        for i in range(args.poses):
            if i > 0:
                tt.step(step_deg)                  # forward only: keeps gear backlash consistent
            angle = i * step_deg
            time.sleep(0.05)
            for _ in range(2):                     # drop frames captured during the move
                freenect.sync_get_depth(0, freenect.DEPTH_REGISTERED)
            depth = grab_averaged_depth(args.avg)
            color = grab_color()
            cv2.imwrite(os.path.join(args.out, f"depth_{i:03d}.png"), depth)
            cv2.imwrite(os.path.join(args.out, f"color_{i:03d}.png"), color)
            angles.append(angle)
            h, w = depth.shape
            centre = depth[h // 4: 3 * h // 4, w // 4: 3 * w // 4]     # where the object should be
            print(f"pose {i + 1}/{args.poses}  angle {angle:7.2f}  "
                  f"valid depth {np.count_nonzero(depth) / depth.size:5.1%}  "
                  f"centre region {np.count_nonzero(centre) / centre.size:5.1%}")
        tt.goto(0)

    freenect.sync_stop()
    meta = {
        "poses": args.poses,
        "step_deg": step_deg,
        "angles_deg": angles,
        "depth_frames_averaged": args.avg,
        "depth_units": "millimetres, registered to colour image, 0 = invalid",
        # Typical Kinect v1 values: replace with your own calibration when you have it.
        "intrinsics_assumed": {"width": 640, "height": 480, "fx": 525.0, "fy": 525.0, "cx": 319.5, "cy": 239.5},
    }
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("done ->", args.out)


if __name__ == "__main__":
    main()
