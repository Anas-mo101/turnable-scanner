"""Printable marker sheet for the turntable: a ring of ArUco markers around a clear centre, plus a 100 mm scale bar.

    .venv/bin/python tools/make_markers.py --out tools/marker_sheet_A4.pdf

PRINT AT 100% (no "fit to page"), then check the 100 mm bar against a ruler.  Cut out the disc along the grey
circle and stick it flat on the platter (matt paper, no creases).  Keep the object inside the clear centre.
"""
import argparse
import math

import cv2
import numpy as np
from PIL import Image

PAPER = {"A4": (210.0, 297.0), "Letter": (215.9, 279.4)}


def make(paper="A4", disc=200.0, marker=35.0, count=6, dpi=300, first_id=0):
    pw, ph = PAPER[paper]
    px = lambda mm: mm * dpi / 25.4
    img = np.full((int(round(px(ph))), int(round(px(pw)))), 255, np.uint8)
    cx, cy = px(pw / 2), px(disc / 2 + 12)                       # disc near the top, scale bar below
    cv2.circle(img, (int(cx), int(cy)), int(px(disc / 2)), 170, max(1, int(px(0.3))), cv2.LINE_AA)
    d = cv2.aruco.Dictionary_get(cv2.aruco.DICT_4X4_50)
    ring_r = disc / 2 - 8 - marker * math.sqrt(2) / 2          # keeps the marker corners inside the disc
    side = int(round(px(marker)))
    modules = 6                                                # 4x4 bits + black border
    for k in range(count):
        a = 2 * math.pi * k / count
        m = cv2.aruco.drawMarker(d, first_id + k, modules * 20)
        m = cv2.resize(m, (side, side), interpolation=cv2.INTER_NEAREST)
        # marker pointing outward so every marker has a different orientation
        rot = int(round(-math.degrees(a) / 90)) % 4
        m = np.rot90(m, rot)
        x = int(round(cx + px(ring_r) * math.cos(a) - side / 2))
        y = int(round(cy + px(ring_r) * math.sin(a) - side / 2))
        img[y:y + side, x:x + side] = m
    # centre cross
    L = int(px(4))
    cv2.line(img, (int(cx) - L, int(cy)), (int(cx) + L, int(cy)), 0, 2)
    cv2.line(img, (int(cx), int(cy) - L), (int(cx), int(cy) + L), 0, 2)
    # 100 mm scale bar with 10 mm ticks
    y0 = int(px(disc + 12 + 22))
    x0 = int(round(cx - px(50)))
    cv2.line(img, (x0, y0), (x0 + int(round(px(100))), y0), 0, max(2, int(px(0.4))))
    for i in range(11):
        xx = x0 + int(round(px(10 * i)))
        cv2.line(img, (xx, y0 - int(px(4 if i % 5 == 0 else 2.5))), (xx, y0 + int(px(4 if i % 5 == 0 else 2.5))), 0, max(2, int(px(0.3))))
    txt = f"100 mm - print at 100%, check with a ruler | markers {marker:.0f} mm, ids {first_id}-{first_id + count - 1}, disc {disc:.0f} mm"
    cv2.putText(img, txt, (x0 - int(px(20)), y0 + int(px(12))), cv2.FONT_HERSHEY_SIMPLEX, px(0.045), 0, 2, cv2.LINE_AA)
    return img, dpi


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tools/marker_sheet_A4.pdf")
    ap.add_argument("--paper", default="A4", choices=list(PAPER))
    ap.add_argument("--disc", type=float, default=200.0, help="platter top diameter, mm")
    ap.add_argument("--marker", type=float, default=35.0, help="marker side, mm (>= 35 for 0.55 m)")
    ap.add_argument("--count", type=int, default=6)
    a = ap.parse_args()
    img, dpi = make(a.paper, a.disc, a.marker, a.count)
    Image.fromarray(img).save(a.out, resolution=dpi)
    Image.fromarray(img).save(a.out.rsplit(".", 1)[0] + ".png", dpi=(dpi, dpi))
    print("wrote", a.out, "and the .png; page", a.paper, "at", dpi, "dpi")
