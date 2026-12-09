# Turntable 3D scanner

A motorised turntable and Xbox 360 Kinect (v1) capture rig for 3D scanning objects up to about 50 × 50 × 50 cm. The turntable rotates the object in exact steps; the Kinect captures averaged depth and colour at each pose; reconstruction (planned) fuses the poses into an editable mesh.

## Layout

```
firmware/turntable/turntable.ino   Arduino Nano firmware (serial control)
host/turntable.py                  Python driver and interactive shell for the firmware
host/capture.py                    Turntable + Kinect capture script
host/preview.py                    Live Kinect preview for positioning
host/reconstruct.py                Depth frames to a fused, watertight mesh
host/closemesh.py                  Hole filling / watertight repair (also usable on its own)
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
python3 capture.py --port /dev/ttyUSB0 --out ../scans/mug  --poses 48 --avg 10  # real scan
```

Output per pose: `depth_NNN.png` (16-bit, millimetres, registered to colour, 0 = invalid), `color_NNN.png`, plus `meta.json` with the angles and assumed Kinect intrinsics. The platter always rotates forward only, so gear backlash is consistent.

## Reconstruction

```bash
source env.sh
.venv/bin/python host/reconstruct.py scans/mug
```

(`.venv` has Open3D: `python3 -m venv --system-site-packages .venv && .venv/bin/pip install open3d`.)

1. The first run opens frame 0 and asks for two clicks: a **bare spot on the platter top** (gives the platter plane / "up") and the **middle of the object** (first guess of the rotation axis). They are saved in `setup.json`; use `--reselect` to redo them, or `--platter-px U V --object-px U V` to skip the window.
2. The axis position and tilt, and the rotation direction, are refined from the data (the known angles must make all poses overlap). This takes about 2 minutes; `--reuse-axis` skips it on later runs.
3. Each frame is cropped to a cylinder around the axis (`--radius`, `--min-height`, `--max-height`), then fused with a TSDF volume (`--voxel`, default 2 mm).
4. The mesh is made **watertight** (`closemesh.py`): the open bottom is extended straight down to the platter (z = 0) and closed flat; hidden cavities such as the inside of a mug are extended down to a floor at `--floor` mm (default 8, a guess because the camera cannot see it); small holes are filled; any triangles that cut through each other are removed and re-filled. `--no-close` keeps the open scan surface.
5. Output goes to `<scan>/recon/`: `mesh.ply` (colour), `mesh.stl`, `points.ply`, `axis.json`, `preview.png`. The mesh is in **mm, Z up, origin on the platter at the axis**.

`--smooth N` (Taubin) is off by default because it creates self-intersections, so the mesh would then fail the watertight test; smooth in Blender instead. To close an existing mesh: `.venv/bin/python host/closemesh.py scans/mug/recon/mesh.ply`.

Notes: Open3D 0.20's `ScalableTSDFVolume` returns an empty mesh, so a `UniformTSDFVolume` sized to the object is used (capped at 256^3 voxels). The rotation direction is auto-detected; a near-symmetric object (bottle, vase) cannot confirm it, so check the direction on an asymmetric object.

## Scan setup notes

- Turntable axis about 1.0–1.1 m from the Kinect; sensor 30–40 cm above the object, tilted down 20–30°.
- Plain matte background, no direct sunlight. Spray shiny or dark objects with matte developer spray.
- Under about 5 mm, detail is lost; expect about 3–5 mm accuracy on 30–50 cm objects.

## Status

- [x] Turntable mechanics, electronics, firmware, host driver (tested)
- [x] Kinect Python wrapper built; depth and colour frames read OK
- [x] Capture script tested end to end (48 poses, averaged depth)
- [ ] Kinect calibration (intrinsics are typical defaults)
- [x] Turntable-axis calibration from the data (host/reconstruct.py)
- [x] Open3D reconstruction, verified on an asymmetric mug: width within 1%, height about 3 mm short (thin rim eroded)
- [x] Watertight mesh (closemesh.py)
- [ ] Second-pass scan to cover the underside, and mesh merging
