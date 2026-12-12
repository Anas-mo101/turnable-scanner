# Scan improvements: roadmap

State on 2026-12-11: about 0.5 mm on clean features (checked against a ruler only); fused surface noise about 0.2 mm;
registration floor 0.8-1.0 mm per view from the Kinect plus about 0.4 mm alignment error that grows with the angle
between views; scale calibrated from the marker sheet (fx = fy = 513).

| # | Improvement | Why / evidence | Status |
|---|---|---|---|
| 1 | **Printed reference part** with exactly known dimensions (parallel faces, bore, boss, steps, thin slot) | Without ground truth a scan error cannot be told from an imperfect part (the test part's side faces lean 3-4 deg apart in the scan) | **built** (`cad/refpart.stl`, `scan verify`), tested in simulation only: print it, caliper it, scan it |
| 2 | **Merge scans from several camera heights** | The camera looks down from about 28 deg: tops, recesses and slot insides are the weakest areas | **done, needs a real-part test** (`scan merge`, web UI) |
| 3 | **Merge scans of the object in different orientations** (flip it to scan the underside); N scans, not only 2 | Recesses under the part cannot be seen from above | **done in simulation, needs a real-part test**; weakly fixed flips are detected and warned about |
| 4 | **Per-view alignment refinement** (angle and position of each pose) | About 0.4 mm alignment error; the hold-out test can measure the gain | open |
| 5 | **Separate horizontal and vertical scale** (fx vs fy, depth scale) | Height read 73.3 mm against 72.5 mm on the ruler | open (needs 1) |
| 6 | **More poses at 0.5 m** (144) | Depth steps are fixed per view, so more views might smooth the surface | open, cheap to test |

Priority set by the user: 2 and 3 first, merging N scans (more than two heights/orientations).
