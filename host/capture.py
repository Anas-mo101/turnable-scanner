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
import os, sys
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


def changed_pixels(a, b, thresh_mm=3):
    """Number of centre-region pixels whose depth differs by more than thresh_mm between two frames."""
    h, w = a.shape
    sl = (slice(h // 4, 3 * h // 4), slice(w // 4, 3 * w // 4))
    a, b = a[sl].astype(np.int32), b[sl].astype(np.int32)
    ok = (a > 0) & (b > 0)
    return int((np.abs(a - b)[ok] > thresh_mm).sum())


def _gray(img):
    g = cv2.cvtColor(cv2.resize(img, (640, 480)), cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(g, (5, 5), 0).astype(int)[120:360, 160:480]


def grab_color():
    rgb, _ts = freenect.sync_get_video()
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


MAX_DISTANCE_MM = 650


def view_problem(color, depth):
    """What is wrong with the camera position, or None.  The distance is read AT THE MARKERS: the middle of the
    picture is often the wall behind the platter, which says nothing about how far away the platter is."""
    from markers import detect
    found = detect(cv2.cvtColor(color, cv2.COLOR_BGR2GRAY))
    dists = []
    for corners in found.values():
        mask = np.zeros(depth.shape, np.uint8)
        cv2.fillConvexPoly(mask, corners.astype(np.int32), 1)
        v = depth[(mask > 0) & (depth > 0)]
        if len(v):
            dists.append(float(np.median(v)))
    dist = float(np.median(dists)) if dists else None
    print(f"   view check: {len(found)} marker(s) visible"
          + (f", platter about {dist:.0f} mm away" if dist else ", no depth on them"))
    if dist and dist > MAX_DISTANCE_MM:
        return f"the camera is too far away: {dist:.0f} mm (aim for 500-600 mm)"
    if len(found) < 3:
        return (f"only {len(found)} marker(s) visible, 3 or more are needed: keep the whole sheet in view "
                "and the camera 500-600 mm away")
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--poses", type=int, default=48, help="poses per full turn")
    ap.add_argument("--avg", type=int, default=10, help="depth frames averaged per pose")
    ap.add_argument("--settle", type=int, default=500, help="ms to wait after each move")
    ap.add_argument("--check-view", action="store_true", help="only check the camera position, record nothing")
    ap.add_argument("--allow-static", action="store_true", help="do not abort when the scene does not change while turning")
    ap.add_argument("--warmup", type=float, default=45.0, help="seconds to stream before pose 0")
    ap.add_argument("--speed", type=float, default=15.0, help="platter deg/s")
    args = ap.parse_args()

    if args.check_view:
        for _ in range(30):                        # the first frames are often stale
            freenect.sync_get_depth(0, freenect.DEPTH_REGISTERED)
            freenect.sync_get_video()
        problem = view_problem(grab_color(), grab_averaged_depth(5))
        freenect.sync_stop()
        if problem:
            sys.exit(f"Not started: {problem}. To scan anyway, tick 'scan even if the view check fails' "
                     "(command line: --allow-far).")
        return

    os.makedirs(args.out, exist_ok=True)
    step_deg = 360.0 / args.poses

    # Kinect needs a moment, and the first frames are often stale.
    # Exposure and depth drift for the first poses, so stream for a while first.
    t_end = time.time() + args.warmup
    while time.time() < t_end or time.time() < t_end + 1:
        freenect.sync_get_depth(0, freenect.DEPTH_REGISTERED)
        freenect.sync_get_video()
        if time.time() >= t_end:
            break

    with Turntable(args.port) as tt:
        tt.speed(args.speed)
        tt.settle(args.settle)
        angles = []
        first_depth, first_gray, motion_checked = None, None, False
        for i in range(args.poses):
            if i > 0:
                tt.step(step_deg)                  # forward only: keeps gear backlash consistent
            angle = i * step_deg
            time.sleep(0.05)
            for _ in range(2):                     # drop frames captured during the move
                freenect.sync_get_depth(0, freenect.DEPTH_REGISTERED)
            depth = grab_averaged_depth(args.avg)
            if i == 0:
                first_depth = depth
            color = grab_color()
            if i == 0:
                first_gray = _gray(color)
            elif not motion_checked and angle >= 30:
                # Is the platter really turning?  After 30 degrees the picture of the object must have changed.
                # Colour, not depth: depth drifts for the first minute after the Kinect starts.
                motion_checked = True
                moved = int((np.abs(_gray(color) - first_gray) > 25).sum())
                if moved < 300:
                    print("\n" + "!" * 78)
                    print(f"!! after {angle:.0f} degrees the picture is unchanged ({moved} pixels differ): the platter is NOT turning.")
                    print("!! Check the 12 V motor supply, the driver enable, the motor cable and the gear mesh.")
                    print("!" * 78 + "\n")
                    if not args.allow_static:
                        tt.goto(0)
                        sys.exit("Aborted: nothing moved. Fix the turntable, or pass --allow-static if the object "
                                 "is perfectly rotationally symmetric and has no marks.")
                else:
                    print(f"   rotation check OK: {moved} pixels changed after {angle:.0f} degrees")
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
