# Turntable 3D scanner

A motorised turntable and Xbox 360 Kinect (v1) capture rig for 3D scanning objects up to about 50 × 50 × 50 cm. The turntable rotates the object in exact steps; the Kinect captures averaged depth and colour at each pose; reconstruction fuses the poses into a mesh (closed for editing, open for measuring). Realistic accuracy on small matte parts is about 0.5 mm after scale calibration.

## Quick start: the `scan` command

Everything goes through one command (it sets up the libfreenect paths and the virtualenv itself):

```bash
./scan capture bracket       # warm up, turn the platter, record 72 poses (about 4 min)
./scan build bracket         # closed mesh.stl + mesh_open.stl for measuring (about 5 min, 1 min with --reuse-axis)
./scan measure bracket       # planes, cylinders, distances -> scans/bracket/recon/measure.txt
./scan all bracket           # the three in a row
./scan list                  # all scans: C captured, S setup, B built, M measured
./scan status bracket        # details and file paths
./scan calibrate NAME        # once per camera setup: Kinect scale from the marker sheet in that scan
./scan check NAME            # turntable report from the markers (direction, angle error, wobble)
./scan preview               # live view to position the camera
./scan turntable             # interactive turntable shell
./scan config                # settings in use
```

### Web interface

```bash
./scan gui            # opens http://localhost:8080
./scan gui --lan      # also reachable from your phone on the same network (no password: trusted networks only)
```

- **Live view**: colour with the detected markers outlined, depth beside it, the distance at the centre and a centre line to put the axis on; turntable jog buttons.
- **New scan**: name, poses, averaging; optionally builds and measures right after.
- **Scan page**: build, fast rebuild (keeps the axis), measure, turntable check, scale calibration; 3D view of the scanned or the closed mesh (10 mm grid on the platter); measurements; STL downloads.
- One job runs at a time, with progress, the log and a Stop button. The live view and the turntable connection are released automatically when a capture starts (only one program can use the Kinect).

### Docker

The whole tool also runs in a container (libfreenect with its local patches, Open3D and the web interface are built into the image; nothing to install on the host but Docker):

```bash
cp .env.example .env                  # optional: port, LAN access, turntable device, user
docker compose up -d --build          # web interface on http://localhost:8080
docker compose logs -f                # server log
docker compose run --rm scanner list  # any scan command: capture NAME, build NAME, measure NAME, ...
docker compose down
```

- Scans, `scanner.toml` and the Kinect calibration (`host/kinect_calib.json`) are mounted from this folder, so they are shared with the native `./scan`. Files are written as your user (UID/GID in `.env`, default 1000).
- Hardware: `/dev/bus/usb` is mounted and USB devices are allowed (the Kinect re-enumerates while starting, so a fixed device path would not do); the turntable is `TURNTABLE_DEVICE` (default `/dev/ttyUSB0`), which **must exist when the container starts**: plug the Nano in first, and `docker compose up -d` again after replugging it if its name changed.
- **Development with hot reload:**
  ```bash
  docker compose -f docker-compose.yml -f docker-compose.dev.yml up --build
  ```
  The code is mounted from this folder and `scan gui --dev` runs the server with a reloader: a change to Python in `scanner/` restarts the server in a few seconds (a running job is lost; the live view and the serial port are released on restart); scripts in `host/` and `tools/` are used as they are by the next job (every step starts them fresh); page files in `scanner/static/` are served fresh, so a browser refresh is enough. Rebuild the image only when `docker/requirements.txt` or the Dockerfile changes.
- **Image:** 820 MB (the first version was 2.35 GB). `python:3.12-slim`; Python packages are built in a first stage and only the finished virtualenv is copied over; Open3D is the CPU wheel installed without its Jupyter/web extras (only the few packages `import open3d` really needs are pinned in `docker/requirements.txt`) and without its TensorFlow/PyTorch libraries and GUI resources; OpenCV is the headless 4.6 wheel; the Mesa driver stack that `libgl1` would pull in is skipped. apt and pip downloads are cached by BuildKit, and the app code is the last layer: a code-only rebuild takes about 10 s, a dependency change a few minutes.
- Only one program can use the Kinect: stop the native `./scan gui` / `preview` before starting the container, and the other way round.
- By default the port is bound to localhost only; `SCANNER_BIND=0.0.0.0` in `.env` opens it to the network (no password).

Settings are in `scanner.toml` (port, poses, sheet print scale, build options); options such as `--poses 36` override them for one run. With the marker sheet on the platter no clicks are needed: the platter and axis are found from the markers (`setup.json`, source "markers"). Without the sheet, `./scan build NAME --click` opens the click window. `--axis-from OTHER` reuses the axis of an earlier scan made from the same camera position. Each step logs to `scans/NAME/logs/`.

The scripts in `host/` still work on their own (below); `scanner/` is the core both the command and the planned GUI use: `config.py` (settings), `project.py` (scan folders and their state), `steps.py` (each step as a child process with progress callbacks).

Deleting a scan: `scan delete NAME` (asks first; `--yes` skips the question), or the **Delete scan** button in the web interface (shows the size and any merges built from it, cannot be undone, refused while a job runs). Only plain folders inside the scans directory are ever removed.

## Checking accuracy with the reference part

`cad/refpart.stl` (80 x 55 x 40 mm) has steps, a boss, a bore, a slot and an underside pocket of known size.

1. Print it upright, no supports, in a **matte, light** filament (no silk or glossy, not black). 0.2 mm layers or finer.
2. Measure the print with calipers and write the values into `cad/refpart_dims.toml`: printers are off by 0.1-0.3 mm, about the size of the error being measured.
3. Scan and build it like any object, then `./scan verify NAME`, or press **Verify reference part** on the scan in the web interface (table and colour map appear under the 3D view).

Before recording, a scan now checks the camera position: it does not start if the markers are over 650 mm away or fewer than 3 are visible (tick **scan even if the view check fails**, or `--allow-far`).

The report gives the surface error, every dimension against your caliper value, and a horizontal / vertical scale fit; `recon/refcheck.png` shows where the scan is inside (blue) or outside (red) the true surface. To judge merging, verify each single scan and then the merged one.

## Merging scans (other camera heights, flipped object)

One camera position cannot see tops, undersides, or the inside of recesses. Scan the object several times and merge:

```bash
scan capture low            # camera at the first height
scan capture high           # move the camera up (marker sheet still on the platter), scan again
scan capture flipped        # turn the object over (or onto its side), scan again
scan build low; scan build high; scan build flipped      # or `scan all NAME` for each
scan merge bracket low high flipped                      # first scan listed = main scan
scan measure bracket
```

In the web interface: tick the built scans in **Merge scans**, choose the **Main scan**, name the result, press the button. `--orient same` (GUI: "did not move") restricts the search to scans where only the camera height changed; the default also tries the object flipped or on its side. A merge is a scan folder of its own (`scans/bracket/recon/`: `mesh_open.stl` for measuring, `mesh.stl` closed, `merge.json` with the transforms and quality figures).

How it works (`host/merge.py`): every further scan is aligned to the ones already merged (6 "face up" starting orientations x 36 turns, coarse then fine point-to-plane ICP); with three or more scans every scan is then re-aligned against all the others, twice; the aligned surfaces are resampled to oriented points, merged on a 0.3 mm grid and turned into one surface by Poisson reconstruction. (`merge.py --fill` keeps the first scan whole and only fills its gaps, within 2 mm, from the others; on the reference part it was not clearly better than averaging.) If the object stood the same way in all scans its base is closed like a single scan's; otherwise only what the scans actually saw is kept, and the rest stays open (`mesh.stl` fills it with a guess).

What to expect, from simulated scans of a part with an underside pocket (`tools/evalmerge.py`, known geometry; coverage counts the surface above the 3 mm base cut):

| scans merged | mean error | worst 1% | surface covered | underside seen |
|---|---|---|---|---|
| one height (25 deg) | 0.19 mm | 0.53 mm | 91.4% | 0% |
| two heights (25, 45 deg) | 0.17 mm | 0.43 mm | 93.2% | 0% |
| + flipped over | 0.26 mm | 0.61 mm | 94.6% | 9% |
| + lying on its side | 0.19 mm | 0.51 mm | 95.0% | 20% |
| + flipped over, camera higher (60 deg) | 0.20 mm | 0.45 mm | 95.5% | 46% |

- **Several heights alone add little** on a part like this; the gain comes from showing the object in other orientations.
- **A flipped scan alone can be off by about 1 mm.** Two scans of a prismatic part that is flipped share only vertical walls, which cannot fix the position along the vertical. The merge measures this and prints a WARNING naming the weak direction; a scan with the object lying on its side removes it (table rows 3 and 4).
- Real-world accuracy of merges is not yet verified against a ruler; the table is simulation.

## Layout

```
firmware/turntable/turntable.ino   Arduino Nano firmware (serial control)
scan                               The single command (see Quick start); `scan gui` for the web interface
scanner.toml                       Settings for it
Dockerfile, docker-compose.yml     Container build and run (see Docker); docker/ holds the libfreenect patch
scanner/                           Core package: config, project state, steps with progress
host/turntable.py                  Python driver and interactive shell for the firmware
host/capture.py                    Turntable + Kinect capture script
host/preview.py                    Live Kinect preview for positioning
host/reconstruct.py                Depth frames to a fused, watertight mesh
host/closemesh.py                  Hole filling / watertight repair (also usable on its own)
host/axiscal.py                    Rotation-axis calibration from the scan data
host/measure.py                    Plane / cylinder fits for dimensions
host/markers.py                    Marker-sheet analysis: scale (focal length), turntable angle check
host/kinect_calib.json             Calibrated intrinsics (written by markers.py, used by reconstruct.py)
tools/make_markers.py              Printable marker sheet (tools/marker_sheet_A4.pdf)
tools/                             Simulator, ground-truth evaluation, hold-out check
wiring/index.html                  Wiring diagram (open in a browser)
cad/turntable.FCStd                FreeCAD model of the turntable fixture
fixture_images/                    Screenshots of the CAD model
scans/                             Capture output (not tracked by git)
```

## Hardware

- Arduino Nano, BTT TMC2208 V3.0 driver (standalone, 1/16 microstepping), NEMA17 motor, 12 V 5 A supply, 100 µF capacitor across the motor supply
- Drive: 30-tooth pinion on the motor, 185-tooth internal gear on the rotating bed (19,733.33 microsteps per platter turn)
- Xbox 360 Kinect (v1) with its 12 V adapter and a Kinect-to-USB adapter
- Pins: D2 STEP, D3 DIR, D4 EN (active low). No switches, no homing: the start position is 0°.
- Driver current: Vref about 1.5 V for the 1.5 A motor (I_RMS ≈ Vref × 0.71). Measure on the pot's metal screw with the 12 V on and the motor disconnected.

See `wiring/index.html` for the full diagram.

## Firmware

1. Install the **AccelStepper** library in the Arduino IDE.
2. Open `firmware/turntable/turntable.ino`, select **Arduino Nano** (try *ATmega328P (Old Bootloader)* if upload fails), upload.
3. Serial Monitor at 115200 baud should print `READY TURNTABLE SPR 19733.33`.

Serial protocol, 115200 baud, one command per line, angles in platter degrees:

| Command | Reply | Notes |
|---|---|---|
| `PING` | `OK PONG` | |
| `VER` | `OK TURNTABLE 2 SPR <n>` | |
| `POS?` | `POS <deg>` | |
| `ZERO` | `OK ZERO` | current position becomes 0 |
| `STEP <deg>` | `DONE <deg>` | relative move |
| `GOTO <deg>` | `DONE <deg>` | absolute move |
| `SPEED <deg/s>` | `OK SPEED ...` | max 60, default 15 |
| `ACCEL <deg/s²>` | `OK ACCEL ...` | max 200, default 30 |
| `SETTLE <ms>` | `OK SETTLE ...` | wait after each move before `DONE`, default 400 |
| `EN <0\|1>` | `OK EN ...` | 0 releases the motor |
| `IDLE <ms>` | `OK IDLE ...` | release the motor this long after the last move (default 10000, 0 = never) |
| `STOP` | `DONE <deg>` | decelerates to a stop |

Errors reply `ERR <reason>` (`BUSY`, `BAD_ARG`, `RANGE`, `UNKNOWN`).

**Important:** opening the serial port resets the Nano, which sets the position to 0° without moving the platter. Put the bed on its start mark before connecting, and keep one connection open for a whole scan.

## Host setup (Ubuntu)

```bash
sudo apt install python3-serial
sudo usermod -aG dialout $USER        # then log out and back in
sudo apt install freenect             # provides freenect-glview for a quick sensor test
sudo apt install cmake build-essential libusb-1.0-0-dev python3-dev python3-numpy cython3
```

### Kinect Python wrapper (built from source)

Ubuntu has no Python wrapper for libfreenect, so it is built from source and installed under
`/mount/nvme/opt/libfreenect` (source in `/mount/nvme/src/libfreenect`, v0.7.5). Two local patches
were needed for the Xbox 360 Kinect (model 1473) on this machine:

1. `src/usb_libusb10.c`: `fnusb_keep_alive_led()` returns immediately. Its audio-device reset made the
   camera fail to open (`LIBUSB_ERROR_IO`).
2. `wrappers/c_sync/libfreenect_sync.c` line 225: request `FREENECT_DEVICE_CAMERA` only. Requesting the motor
   pulls in the audio device, which needs a firmware file we do not have. Tilt and LED are not used.

Rebuild: `cd /mount/nvme/src/libfreenect/build && cmake .. -DCMAKE_BUILD_TYPE=Release -DBUILD_PYTHON3=ON
-DBUILD_EXAMPLES=OFF -DBUILD_FAKENECT=OFF -DBUILD_OPENNI2_DRIVER=OFF -DCMAKE_INSTALL_PREFIX=/mount/nvme/opt/libfreenect && make -j4 && make install`

Before running `capture.py`, load the environment in each new terminal:

```bash
source /mount/nvme/turntable-scanner/env.sh
```

A few `Invalid magic` / `Lost too many packets` lines are USB packet loss on the Kinect stream; it
resyncs itself. Plug the Kinect into its own port (not a shared hub) if it gets frequent.

numpy and OpenCV are already installed system-wide. Later steps (Open3D) will need a venv: `python3 -m venv --system-site-packages .venv`.

## Usage

Interactive turntable shell:

```bash
cd host
python3 turntable.py /dev/ttyUSB0
> step 10
> pos
> goto 0
```

Capture (needs the Kinect working; test it with `freenect-glview` first):

```bash
source ../env.sh
cd host
python3 capture.py --port /dev/ttyUSB0 --out ../scans/test --poses 12 --avg 5   # quick test
python3 -u capture.py --port /dev/ttyUSB0 --out ../scans/part --poses 72 --avg 5  # real scan (about 8 min)
```

Close `preview.py` / `freenect-glview` first (otherwise `LIBUSB_ERROR_BUSY`). The script streams for 45 s before pose 0 (`--warmup`): exposure and depth drift for the first poses otherwise. After 30 degrees it compares the colour image with pose 0 and **aborts if nothing changed** (platter not turning: 12 V supply, driver, gear). `--allow-static` overrides that for a perfectly symmetric, unmarked object. More depth averaging (`--avg`) barely helps: the Kinect's depth steps are the same on every frame of a static view.

Output per pose: `depth_NNN.png` (16-bit, millimetres, registered to colour, 0 = invalid), `color_NNN.png`, plus `meta.json` with the angles and assumed Kinect intrinsics. The platter always rotates forward only, so gear backlash is consistent.

## Reconstruction

```bash
source env.sh
.venv/bin/python host/reconstruct.py scans/mug
.venv/bin/python host/measure.py scans/mug/recon/mesh_open.stl     # dimensions of flats and bores
```

(`.venv` has Open3D: `python3 -m venv --system-site-packages .venv && .venv/bin/pip install open3d`.)

1. The first run opens frame 0 and asks for two clicks: a **bare spot on the platter top** (gives the platter plane / "up") and the **middle of the object** (first guess of the rotation axis). They are saved in `setup.json`; use `--reselect` to redo them, or `--platter-px U V --object-px U V` to skip the window. The second click only has to be roughly right: the axis search covers +-90 mm.
2. The axis position, tilt and rotation direction are found from the data (`host/axiscal.py`: dense clouds, point-to-plane residuals, a global search, then an ICP-style fit). `--reuse-axis` skips it on later runs. Calibrate once on an **asymmetric, off-centre** object and reuse the axis for everything else while the camera and turntable stay put: a symmetric object (mug, bottle) carries almost no information about the axis position or rotation direction (the program warns when the direction is not clear-cut).
3. Each frame is cropped to a cylinder around the axis, glancing-angle pixels are dropped (`--grazing`), and the frames are fused with a TSDF volume (`--voxel` 1 mm, `--trunc` 3 voxels, which gave the least bias on real scans; the voxel grows automatically for big objects).
4. **Base** (`--base cut`, default): the platter right around the object is fused too, its plane is fitted on the fused mesh (about 0.3 mm noise on the marker sheet), the mesh is levelled so the platter is exactly z = 0, and the object is cut off it with a flat, clean edge at the TSDF truncation distance (3 mm). Lower than that, wall and platter blend into a flare (the outline grows by about 2 mm per side). The walls are then extended straight down from the cut, which is exact for vertical walls. The underside itself is never seen, so the bottom is closed flat: recesses underneath need a second scan with the part on its side. `--base-cut MM` sets the height; `--base crop` is the old behaviour (everything below `--min-height`, 6 mm, dropped, which left a solid 6.5 mm block). If the platter plane cannot be found (bad platter click), it warns and cuts at `--min-height`.
5. `mesh_open.stl` is the scanned surface only, **use this for measuring**. `mesh.ply/stl` is closed for printing and editing: `--close poisson` (default) is always closed and manifold but rounds sharp edges by about 0.1 mm and thickens thin walls by about 0.2 mm; `--close patch` fills holes triangle by triangle (sharper, may fail); `--no-close` skips it.
6. Output goes to `<scan>/recon/`: `mesh_open.stl`, `mesh.ply`, `mesh.stl`, `points.ply`, `axis.json`, `preview.png`. Units are **mm, Z up, origin on the platter at the axis**.

`--diag` prints the registration residual against the angular separation of frame pairs: flat means sensor noise, rising means pose or axis error.

Intrinsics come from `host/kinect_calib.json` when it exists (see Scale calibration), else from `meta.json`; `--fx/--fy/--cx/--cy` override both. Simulated scans always use their own values.

`--smooth N` (Taubin) is off by default because it creates self-intersections; smooth in Blender instead.

### Measuring

`host/measure.py` prints the bounding box and fits planes and cylinders to the surface: diameters, flatness, and distances between parallel faces (wall thickness, slot width, height of a step). A fit over thousands of points is far better than picking two vertices (on the simulated test part it recovers 24.01 mm for a 24 mm boss and 11.99 mm for a 12 mm slot).

### Checking accuracy (no hardware needed)

`tools/` holds a benchmark with a **known answer**:

```bash
.venv/bin/python tools/sim_scan.py scans/sim_a --poses 72 --avg 30      # render a Kinect-like scan of a test part
.venv/bin/python host/reconstruct.py scans/sim_a                          # reconstruct it
.venv/bin/python tools/evaluate.py scans/sim_a                            # compare with the true part
.venv/bin/python tools/holdout.py scans/x --recon scans/x/h              # real scans: predict frames the mesh never saw
```

`holdout.py` works on real scans: build the mesh from the even frames (`reconstruct.py --frame-step 2`), then it predicts the odd frames' depth and reports the error (RMS, median, bias, share of unexplained pixels). It catches wrong rotation direction, bad axis and eroded surfaces, but **not a wrong scale** (focal length), which needs a measured gauge (below).

### What the simulator says (72 poses, part with a 2 mm fin, a 12 mm slot, a 24 mm boss)

| change | surface error vs truth |
|---|---|
| old defaults: 2 mm voxel, truncation 10 mm | 1.4 mm RMS, slot 9.6 instead of 12, fin lost |
| 1 mm voxel, truncation 2-2.5 voxels | 0.11-0.15 mm RMS, slot 11.99, fin 2.0-2.3 |
| old axis calibration | axis wrong by 23 mm (it measured sampling density) |
| new axis calibration | axis within 0.15 mm / 0.01 deg, direction 3.7x better than the wrong one |
| averaging 1 vs 30 depth frames per pose | 0.16 vs 0.12 mm (fusing 72 poses already averages) |
| 36 vs 72 poses, camera at 0.65 vs 0.9 m | no meaningful difference |
| turntable angle error 0.3 deg (1 sigma) | none |
| **focal length 2 % wrong** | **0.55 mm RMS, a 24 mm boss measures 23.35** |

So once the pipeline is right the sensor noise is not the limit; a wrong **focal length / scale** is. The real Kinect's depth noise after 30-frame averaging was measured at 0.31 mm at 0.75 m, the same level the simulator uses.

### Scale calibration with the marker sheet (once per Kinect)

The pipeline assumed fx = fy = 525 (typical Kinect values). This unit's real value is **513**: with 525, every scan came out about 2 % too small. The scan itself cannot reveal a scale error, so a printed reference is used:

1. `python3 tools/make_markers.py` writes `tools/marker_sheet_A4.pdf`: a 200 mm disc with six 35 mm ArUco markers in a ring and a 100 mm scale bar. Print it at 100 % on matt paper, measure the bar with a ruler (here it was 101 mm, so `--print-scale 1.01`), cut out the disc and stick it flat on the platter.
2. Scan any object on it, then:
   ```bash
   cd host
   python3 markers.py ../scans/NAME --print-scale 1.01 --solve-fx --save
   ```
   This finds the fx at which the marker ring measures its printed radius, writes `host/kinect_calib.json` (used by `reconstruct.py` from then on), and prints a turntable check (direction, angle error per frame, wobble).
3. Redo it after moving the Kinect a lot or changing the sheet. Keep the sheet on the platter anyway: it gives good depth where the black platter gave none.

What the markers showed on the first run (`scans/mk1`): a full turn is within 0.06 % of commanded, angle error 0.28 deg RMS (about 0.25 mm at 50 mm from the axis), platter wobble 0.24 mm. The mechanics are not the limit.

Do **not** use the axis from the markers for fusion (`--write-axis` is kept for experiments). Markers are found in the colour image, and the Kinect's colour-to-depth registration is off by a few pixels, which put that axis 6 mm away from the data-based one and gave a bloated mesh. The ring radius is a centre-to-centre distance, so the same offset barely affects the scale. The marker side lengths read about 6 % small (blurred, foreshortened corners), so the ring is used, not the sides.

### Real-scan results (wooden test part, camera 0.55 m, 72 poses, fx 513)

| feature | scan | ruler |
|---|---|---|
| width | 73.3-75.0 mm | 73.0 mm |
| height | 73.2 mm (72.05 before the base fit moved z = 0 by 1.2 mm) | 72.5 mm |
| slot round end | 26.8 mm (at fx 525) | 27 mm |
| side face to side face | 38.5-39.0 mm | 39 mm |

The two side faces come out 3-4 deg from parallel in the scan, so that distance changes by about 1 mm with height; `measure.py` flags such pairs. Fitted flat faces have 0.15-0.19 mm RMS flatness, so the fused surface is smooth; the frame-to-frame registration residual is about 0.8 mm (sensor noise), and the axis calibration fits to about 0.9 mm.

## Scan setup notes

- Camera about 0.55 m from the object (the Kinect reads nothing closer than about 0.5 m), 30-40 cm above it, tilted down 20-35°. Closer is better: depth resolution goes with the square of the distance.
- `capture.py` aborts if the platter does not turn; the marker sheet makes sure there is always something asymmetric to see.
- Keep the marker sheet on the platter: the black platter top returns almost no depth, so its plane cannot be measured without it. Keep the object inside the clear centre (about 95 mm).
- Plain matte background, no direct sunlight. Spray shiny or dark objects with matte developer spray.
- Expect about 0.5 mm on well-viewed matte surfaces of small objects with the scale calibrated (checked so far with a ruler only), and a few mm on large (30-50 cm) objects. Not suited for tolerances below about 0.5 mm.

## Status

- [x] Turntable mechanics, electronics, firmware, host driver (tested)
- [x] Kinect Python wrapper built; depth and colour frames read OK
- [x] Capture script tested end to end (48 poses, averaged depth)
- [x] Kinect scale calibration from the marker sheet (fx = fy = 513, host/kinect_calib.json); checked with a ruler, not yet with calipers
- [x] Turntable-axis calibration from the data (host/reconstruct.py)
- [x] Open3D reconstruction, checked against ground truth in simulation (tools/) and on a real scan against ruler measurements (all four within about 0.5 mm)
- [x] Watertight mesh (Poisson, closemesh.py), `mesh_open.stl` for measuring, `measure.py` for dimensions
- [ ] Second-pass scan to cover the underside, and mesh merging
