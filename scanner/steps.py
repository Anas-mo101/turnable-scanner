"""The scan steps, each run as a child process (the Kinect driver and long builds stay isolated, and a GUI
can stop them).  Every step streams its output to a callback and to <scan>/logs/<step>.log, and turns known
lines into a progress fraction.

    on_line(text)            every output line (Kinect driver noise removed)
    on_progress(frac, text)  0..1 and what is happening
"""
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

from . import ROOT
from .config import find_port

HOST = os.path.join(ROOT, "host")
NOISE = re.compile(r"Invalid magic|Lost too many|\[Stream \d+\]|Inconsistent flag|resyncing")

BUILD_STAGES = [("frames loaded", 0.05), ("collecting object points", 0.08), ("calibrating the rotation axis", 0.10),
                ("axis moved", 0.55), ("reusing the saved axis", 0.10), ("fusing", 0.60), ("cropped frames", 0.70),
                ("integrated", 0.75), ("mesh extracted", 0.78), ("closing the mesh", 0.82), ("saved files", 0.95),
                ("preview rendered", 0.98)]


class StepFailed(RuntimeError):
    pass


def run(cmd, log_path, on_line=None, on_progress=None, parse=None, cwd=HOST, on_start=None):
    """Run cmd, stream its lines; raise StepFailed on a non-zero exit (the last lines are in the message)."""
    cmd = [str(c) for c in cmd]
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    tail = []
    with open(log_path, "w") as log:
        log.write(f"# {time.strftime('%Y-%m-%d %H:%M:%S')}  {' '.join(cmd)}\n")
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1, start_new_session=True)
        if on_start:
            on_start(proc)                       # lets a GUI stop it: os.killpg(proc.pid, SIGINT)
        try:
            for line in proc.stdout:
                line = line.rstrip("\n")
                if not line.strip() or NOISE.search(line):
                    continue
                log.write(line + "\n")
                log.flush()
                tail = (tail + [line])[-8:]
                if on_line:
                    on_line(line)
                if on_progress and parse:
                    p = parse(line)
                    if p is not None:
                        on_progress(p, line.strip())
            rc = proc.wait()
        except KeyboardInterrupt:
            os.killpg(proc.pid, signal.SIGINT)
            proc.wait()
            raise
    if rc != 0:
        raise StepFailed(f"{os.path.basename(cmd[2]) if len(cmd) > 2 else cmd[0]} failed (exit {rc}):\n  "
                         + "\n  ".join(tail))
    if on_progress:
        on_progress(1.0, "done")


def _py(script, *args):
    return [sys.executable, "-u", os.path.join(HOST, script), *[str(a) for a in args]]


# ---------------------------------------------------------------- capture
def _parse_capture(n):
    def parse(line):
        m = re.match(r"pose (\d+)/(\d+)", line.strip())
        if m:
            return 0.05 + 0.95 * int(m.group(1)) / int(m.group(2))
        if "rotation check" in line:
            return None
        return None
    return parse


def capture(project, cfg, poses=None, avg=None, port=None, allow_static=False, overwrite=False, allow_far=False, **cb):
    rig = cfg["rig"]
    replace = project.exists() and bool(os.listdir(project.path))
    if replace and not overwrite:
        raise StepFailed(f"{project.path} already exists: pick another name or use --overwrite")
    if not allow_far:                                  # before anything is deleted or the platter moves
        with tempfile.TemporaryDirectory() as tmp:
            run(_py("capture.py", "--check-view", "--port", "-", "--out", tmp), os.path.join(tmp, "view.log"), **cb)
    if replace:
        shutil.rmtree(project.path)
    port = find_port(port or rig["port"])
    poses = poses or rig["poses"]
    cmd = _py("capture.py", "--port", port, "--out", project.path, "--poses", poses, "--avg", avg or rig["avg"],
              "--warmup", rig["warmup"], "--settle", rig["settle"], "--speed", rig["speed"])
    if allow_static:
        cmd.append("--allow-static")
    os.makedirs(project.path, exist_ok=True)
    run(cmd, os.path.join(project.logs, "capture.log"), parse=_parse_capture(poses), **cb)


# ---------------------------------------------------------------- setup (the two clicks, from the markers)
def setup(project, cfg, **cb):
    sh = cfg["sheet"]
    cmd = _py("markers.py", project.path, "--auto-setup", "--print-scale", sh["print_scale"], "--disc", sh["disc"],
              "--marker", sh["marker"], "--count", sh["count"])
    cal = os.path.join(HOST, "kinect_calib.json")
    if os.path.exists(cal):
        cmd += ["--fx", json.load(open(cal))["fx"]]
    run(cmd, os.path.join(project.logs, "setup.log"), **cb)


# ---------------------------------------------------------------- build
def _parse_build(line):
    for key, frac in BUILD_STAGES:
        if key in line:
            return frac
    return None


def _bad_marker_setup(path):
    """A setup written from markers whose axis point lies outside the picture came from a failed marker fit."""
    try:
        sj = json.load(open(path))
        ox, oy = sj["object_px"]
        return sj.get("source") == "markers" and not (0 <= ox < 640 and 0 <= oy < 480)
    except (ValueError, KeyError, OSError):
        return False


def build(project, cfg, axis_from=None, reuse_axis=False, no_close=False, click=False, extra=(), **cb):
    """Reconstruct.  axis_from: another scan whose rotation axis to reuse (same camera and turntable position)."""
    b = cfg["build"]
    sfile = project.file("setup.json")
    if os.path.exists(sfile) and (click or _bad_marker_setup(sfile)):
        os.remove(sfile)                           # --click: reconstruct.py opens its click window (needs a display)
    if not click and not os.path.exists(sfile):
        try:
            setup(project, cfg, on_line=cb.get("on_line"), on_start=cb.get("on_start"))
        except StepFailed as e:
            raise StepFailed(f"{e}\n  no marker sheet found: run  scan build {project.name} --click  "
                             f"to pick the platter and the object by hand")
    os.makedirs(project.recon, exist_ok=True)
    if axis_from is not None:
        src = os.path.join(axis_from.recon, "axis.json")
        if not os.path.exists(src):
            raise StepFailed(f"{axis_from.name} has no axis yet (build it first)")
        shutil.copy(src, os.path.join(project.recon, "axis.json"))
        reuse_axis = True
    cmd = _py("reconstruct.py", project.path, "--voxel", b["voxel_mm"] / 1000.0, "--trunc", b["trunc"],
              "--grazing", b["grazing"], "--close", b["close"], "--base", b["base"])
    if reuse_axis:
        if not os.path.exists(os.path.join(project.recon, "axis.json")):
            raise StepFailed("no saved axis to reuse: build once without --reuse-axis")
        cmd.append("--reuse-axis")
    if no_close:
        cmd.append("--no-close")
    cmd += list(extra)
    run(cmd, os.path.join(project.logs, "build.log"), parse=_parse_build, **cb)


# ---------------------------------------------------------------- merge several scans of one object
MERGE_STAGES = [("registering", 0.05), ("start:", 0.3), ("aligned:", 0.5), ("merging...", 0.6), ("fusing", 0.7),
                ("closing the base", 0.85), ("merged mesh", 0.97)]


def _parse_merge(line):
    for key, frac in reversed(MERGE_STAGES):
        if key in line:
            return frac
    return None


def merge(project, cfg, sources, orient="any", **cb):
    """Merge finished scans (names) into the new scan `project`: different camera heights and/or object orientations."""
    if len(sources) < 2:
        raise StepFailed("need at least two scans to merge")
    if project.name in sources:
        raise StepFailed("the merged scan needs a name of its own")
    if project.exists() and not os.path.exists(project.file("recon", "merge.json")):
        raise StepFailed(f"{project.name} is a real scan, not a merge: pick another name")
    from .project import Project
    for n in sources:
        if not Project(cfg, n).status()["built"]:
            raise StepFailed(f"{n} is not built yet")
    cmd = _py("merge.py", project.name, *sources, "--scans-dir", cfg["paths"]["scans_abs"], "--orient", orient)
    run(cmd, os.path.join(project.logs, "merge.log"), parse=_parse_merge, **cb)


# ---------------------------------------------------------------- measure
def verify(project, cfg, **cb):
    """Compare a built scan of the printed reference part with its true shape (host/refcheck.py)."""
    if not os.path.exists(os.path.join(project.recon, "mesh_open.stl")):
        raise StepFailed(f"{project.name} is not built yet")
    run([sys.executable, "-u", os.path.join(HOST, "refcheck.py"), project.path], os.path.join(project.logs, "verify.log"),
        on_line=cb.get("on_line"), on_progress=cb.get("on_progress"), on_start=cb.get("on_start"))


def measure(project, cfg, **cb):
    mesh = os.path.join(project.recon, "mesh_open.stl")
    if not os.path.exists(mesh):
        raise StepFailed(f"{project.name} is not built yet")
    out = os.path.join(project.recon, "measure.txt")
    lines = []
    keep = lambda l: (lines.append(l), cb["on_line"](l) if cb.get("on_line") else None)
    run([sys.executable, "-u", os.path.join(HOST, "measure.py"), mesh], os.path.join(project.logs, "measure.log"),
        on_line=keep, on_progress=cb.get("on_progress"), on_start=cb.get("on_start"))
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------- scale calibration / turntable check
def calibrate(project, cfg, save=True, **cb):
    sh = cfg["sheet"]
    cmd = _py("markers.py", project.path, "--print-scale", sh["print_scale"], "--disc", sh["disc"],
              "--marker", sh["marker"], "--count", sh["count"])
    cal = os.path.join(HOST, "kinect_calib.json")
    if save:
        cmd += ["--solve-fx", "--save"]
    elif os.path.exists(cal):                       # a check verifies the saved calibration: scale should read ~1.00
        cmd += ["--fx", json.load(open(cal))["fx"]]
    run(cmd, os.path.join(project.logs, "calibrate.log" if save else "check.log"), **cb)
