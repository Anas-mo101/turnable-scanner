"""Live Kinect view for the web interface: writes JPEG frames to stdout, each prefixed by its length (4 bytes,
big-endian).  Left: colour with the detected markers outlined; right: depth (near = warm).  Stops when stdout closes.

    python stream.py [--fps 8]
"""
import argparse
import struct
import sys
import time

import cv2
import freenect
import numpy as np

DICT = cv2.aruco.Dictionary_get(cv2.aruco.DICT_4X4_50)
PARAMS = cv2.aruco.DetectorParameters_create()


def frame():
    rgb = freenect.sync_get_video()
    dep = freenect.sync_get_depth(0, freenect.DEPTH_REGISTERED)
    if rgb is None or dep is None:
        return None
    col = cv2.cvtColor(rgb[0], cv2.COLOR_RGB2BGR)
    d = dep[0].astype(np.float32)
    corners, ids, _ = cv2.aruco.detectMarkers(cv2.cvtColor(col, cv2.COLOR_BGR2GRAY), DICT, parameters=PARAMS)
    n = 0 if ids is None else len(ids)
    if n:
        cv2.aruco.drawDetectedMarkers(col, corners, ids)
    h, w = col.shape[:2]
    cv2.line(col, (w // 2, 0), (w // 2, h), (255, 255, 255), 1)          # centre line: put the axis here
    valid = d > 0
    centre = d[h // 2 - 40:h // 2 + 40, w // 2 - 40:w // 2 + 40]
    cz = float(np.median(centre[centre > 0])) if np.any(centre > 0) else 0.0
    g = np.clip((d - 400) / 900, 0, 1)
    dv = cv2.applyColorMap((255 * (1 - g)).astype(np.uint8), cv2.COLORMAP_JET)
    dv[~valid] = 0
    txt = f"markers {n}   centre {cz / 1000:.2f} m   valid {100 * valid.mean():.0f}%"
    out = np.hstack([col, dv])
    cv2.rectangle(out, (0, 0), (out.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(out, txt, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fps", type=float, default=8.0)
    a = ap.parse_args()
    out = sys.stdout.buffer
    try:
        while True:
            t = time.time()
            img = frame()
            if img is not None:
                ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
                out.write(struct.pack(">I", len(jpg)) + jpg.tobytes())
                out.flush()
            time.sleep(max(0.0, 1.0 / a.fps - (time.time() - t)))
    except (BrokenPipeError, KeyboardInterrupt):
        pass
    finally:
        freenect.sync_stop()


if __name__ == "__main__":
    main()
