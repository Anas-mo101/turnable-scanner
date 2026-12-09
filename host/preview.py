"""Live Kinect preview for positioning the sensor and checking that the object returns depth.

    source ../env.sh
    python3 preview.py

Left: colour. Right: depth, coloured by distance (black = no data).
The yellow box is the measurement region (centre of the image): its median distance and
the share of pixels with valid depth are shown. Aim it at the object.

Keys:  q / Esc quit   s save a snapshot (colour + depth png) into ./snapshots
       +/-  grow / shrink the measurement box
"""
import argparse
import os
import time

import cv2
import numpy as np

import freenect

NEAR_MM, FAR_MM = 500, 1600          # colour scale limits


def depth_to_color(depth_mm):
    d = depth_mm.astype(np.float32)
    t = np.clip((d - NEAR_MM) / (FAR_MM - NEAR_MM), 0, 1)
    img = cv2.applyColorMap((255 * (1 - t)).astype(np.uint8), cv2.COLORMAP_TURBO)
    img[depth_mm == 0] = 0
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--box", type=float, default=0.30, help="measurement box size as a fraction of the image")
    args = ap.parse_args()
    box = args.box

    # discard stale first frames
    for _ in range(3):
        freenect.sync_get_depth(0, freenect.DEPTH_REGISTERED)
        freenect.sync_get_video()

    os.makedirs("snapshots", exist_ok=True)
    t_prev, fps = time.time(), 0.0
    print("q/Esc quit, s snapshot, +/- box size")

    while True:
        r = freenect.sync_get_depth(0, freenect.DEPTH_REGISTERED)
        v = freenect.sync_get_video()
        if r is None or v is None:
            print("no frame from the Kinect")
            break
        depth, rgb = r[0], cv2.cvtColor(v[0], cv2.COLOR_RGB2BGR)
        h, w = depth.shape

        bw, bh = int(w * box), int(h * box)
        x0, y0 = (w - bw) // 2, (h - bh) // 2
        roi = depth[y0:y0 + bh, x0:x0 + bw]
        valid = roi[roi > 0]
        cover = 100.0 * len(valid) / roi.size
        med = int(np.median(valid)) if len(valid) else 0

        dc = depth_to_color(depth)
        left, right = rgb.copy(), dc
        for img in (left, right):
            cv2.rectangle(img, (x0, y0), (x0 + bw, y0 + bh), (0, 255, 255), 2)

        if cover < 20:
            msg, col = f"NO DATA ({cover:.0f}% valid): too close, too shiny or too dark", (0, 0, 255)
        else:
            msg, col = f"{med} mm   ({cover:.0f}% valid)", (0, 255, 0)
        cv2.putText(right, msg, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4)
        cv2.putText(right, msg, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2)
        if 0 < med < 650 and cover >= 20:
            cv2.putText(right, "close to min range: move sensor back", (10, 56),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2)

        now = time.time()
        fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-3)
        t_prev = now
        cv2.putText(left, f"{fps:.0f} fps", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

        cv2.imshow("Kinect preview (q to quit)", np.hstack([left, right]))
        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), 27):
            break
        elif k == ord("s"):
            stamp = time.strftime("%Y%m%d-%H%M%S")
            cv2.imwrite(f"snapshots/color_{stamp}.png", rgb)
            cv2.imwrite(f"snapshots/depth_{stamp}.png", depth)
            print("saved snapshots/*_" + stamp + ".png")
        elif k in (ord("+"), ord("=")):
            box = min(0.9, box + 0.05)
        elif k in (ord("-"), ord("_")):
            box = max(0.05, box - 0.05)

    cv2.destroyAllWindows()
    freenect.sync_stop()


if __name__ == "__main__":
    main()
