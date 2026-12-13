"""scan: one command for the whole turntable-scanner workflow.

    scan list                         all scans and how far each got
    scan status NAME                  details of one scan
    scan capture NAME                 turn the platter and record (settings from scanner.toml)
    scan build NAME                   reconstruct: closed mesh.stl + mesh_open.stl for measuring
    scan merge OUT A B [C ...]        merge scans of one object (other camera heights, flipped over, ...)
    scan delete NAME                  remove a scan from disk (asks first; --yes skips the question)
    scan measure NAME                 planes, cylinders and distances -> recon/measure.txt
    scan verify NAME                  accuracy report for a scan of the printed reference part (cad/refpart.stl)
    scan all NAME                     capture + build + measure
    scan calibrate NAME               solve the Kinect scale from the marker sheet in a scan (once per setup)
    scan check NAME                   turntable report from the markers (direction, angle error, wobble)
    scan preview                      live Kinect view, to position the camera
    scan turntable                    interactive turntable shell (step 10, goto 0, ...)
    scan config                       show the settings in use
    scan gui                          web interface in the browser (--lan: also reachable from your phone)

Settings live in scanner.toml; command-line options override them for one run.
"""
import argparse
import json
import os
import subprocess
import sys
import time

from . import ROOT, config
from .project import Project, list_projects
from . import steps


TTY = sys.stdout.isatty()
_last_bucket = [-1]


def bar(frac, text, width=30):
    frac = max(0.0, min(1.0, frac))
    if not TTY:                                   # piped / logged: one plain line per 10 %
        bucket = int(frac * 10)
        if bucket != _last_bucket[0]:
            _last_bucket[0] = bucket
            print(f"  {100 * frac:3.0f}%  {text[:70]}")
        return
    n = int(round(width * frac))
    sys.stdout.write(f"\r  [{'#' * n}{'.' * (width - n)}] {100 * frac:3.0f}%  {text[:50]:<50}")
    sys.stdout.flush()


def clear_line():
    if TTY:
        sys.stdout.write("\r" + " " * 100 + "\r")


class Reporter:
    """Progress bar for steps that report progress, plain lines for the rest (-v: every line)."""

    def __init__(self, verbose=False):
        self.verbose, self.last = verbose, None

    def on_line(self, line):
        important = any(k in line for k in ("WARNING", "!!", "Abort", "rotation check", "axis moved", "base:",
                                            "size ", "watertight", "solved", "saved ", "setup from markers",
                                            "angle error", "rotation direction", "scale:", "markers seen",
                                            "marker heights", "error"))
        if self.verbose or important:
            clear_line()
            print("  " + line.strip())
            if self.last and TTY:
                bar(*self.last)

    def on_progress(self, frac, text):
        self.last = (frac, text)
        bar(frac, text)
        if frac >= 1.0 and TTY:
            sys.stdout.write("\n")

    def cb(self):
        return {"on_line": self.on_line, "on_progress": self.on_progress}


def show_status(p):
    st = p.status()
    if not p.exists():
        print(f"{p.name}: no such scan ({p.path})")
        return
    steps_done = [k for k in ("captured", "setup", "built", "measured") if st.get(k)]
    print(f"{st['name']}: {', '.join(steps_done) or 'empty'}")
    if st.get("merged_from"):
        print(f"  merged    from {', '.join(st['merged_from'])}")
        for i in st["merge"]["inputs"][1:]:
            print(f"            {i['name']}: {i['start']} start, overlap {i['overlap'] * 100:.0f}%, "
                  f"median distance {i['residual_median_mm']:.2f} mm" + ("  (AMBIGUOUS)" if i["ambiguous"] else "")
                  + ("  (position along one direction weakly fixed)" if i.get("weak_share", 1) < 0.03 else ""))
    if st["captured"]:
        print(f"  captured  {st['captured_at']}, {st['frames']} poses")
    if st["setup"]:
        print(f"  setup     from {st['setup_source']}")
    if st["built"]:
        fit = f", axis fit {st['axis_fit_mm']:.2f} mm" if st.get("axis_fit_mm") else ""
        print(f"  built     {st['built_at']}, fx {st.get('fx')}{fit}")
        print(f"            {os.path.join(p.recon, 'mesh.stl')}  (closed)")
        print(f"            {os.path.join(p.recon, 'mesh_open.stl')}  (for measuring)")
    if st["measured"]:
        print(f"  measured  {os.path.join(p.recon, 'measure.txt')}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="scan", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-v", "--verbose", action="store_true", help="print every line of the underlying tools")
    sub = ap.add_subparsers(dest="cmd", metavar="COMMAND")

    sub.add_parser("list", help="all scans")
    s = sub.add_parser("status", help="details of one scan")
    s.add_argument("name")

    def capture_opts(s):
        s.add_argument("--poses", type=int, help="poses per turn (default from scanner.toml)")
        s.add_argument("--avg", type=int, help="depth frames averaged per pose")
        s.add_argument("--port", help="turntable serial port (default: auto)")
        s.add_argument("--overwrite", action="store_true", help="replace an existing scan of that name")
        s.add_argument("--allow-far", action="store_true", help="scan even if the camera is too far or markers are hidden")
        s.add_argument("--allow-static", action="store_true", help="do not abort if the platter seems not to turn")

    def build_opts(s):
        s.add_argument("--reuse-axis", action="store_true", help="reuse this scan's saved axis (fast rebuild)")
        s.add_argument("--axis-from", metavar="SCAN", help="reuse the axis of another scan (same camera position)")
        s.add_argument("--click", action="store_true", help="pick the platter and object by hand (no marker sheet)")
        s.add_argument("--no-close", action="store_true", help="skip the watertight closing")

    s = sub.add_parser("capture", help="record a scan")
    s.add_argument("name")
    capture_opts(s)
    s = sub.add_parser("build", help="reconstruct a scan")
    s.add_argument("name")
    build_opts(s)
    s = sub.add_parser("merge", help="merge scans of one object from other camera heights / orientations")
    s.add_argument("name", help="name of the merged scan (new)")
    s.add_argument("sources", nargs="+", metavar="SCAN", help="two or more built scans; the first is the reference")
    s.add_argument("--orient", choices=["same", "any"], default="any",
                   help="same: the object did not move, only the camera height changed; any: also flipped / on its side (default)")
    s = sub.add_parser("delete", help="remove a scan from disk")
    s.add_argument("name")
    s.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    s = sub.add_parser("measure", help="fit planes and cylinders")
    s.add_argument("name")
    s = sub.add_parser("verify", help="compare a scan of the reference part with its true shape")
    s.add_argument("name")
    s = sub.add_parser("all", help="capture + build + measure")
    s.add_argument("name")
    capture_opts(s)
    build_opts(s)
    s = sub.add_parser("calibrate", help="solve the Kinect scale from the marker sheet in a scan")
    s.add_argument("name")
    s = sub.add_parser("check", help="turntable report from the markers")
    s.add_argument("name")
    sub.add_parser("preview", help="live Kinect view")
    sub.add_parser("turntable", help="interactive turntable shell")
    sub.add_parser("config", help="show the settings in use")
    s = sub.add_parser("gui", help="web interface")
    s.add_argument("--port", type=int, default=8080)
    s.add_argument("--host", help="address to listen on (default 127.0.0.1; --lan = 0.0.0.0)")
    s.add_argument("--lan", action="store_true", help="listen on the network too (no password: trusted networks only)")
    s.add_argument("--no-browser", action="store_true", help="do not open a browser window")
    s.add_argument("--dev", action="store_true", help="restart the server when its code changes (development)")

    a = ap.parse_args(argv)
    if not a.cmd:
        ap.print_help()
        return 0
    cfg = config.load()
    rep = Reporter(a.verbose)
    proj = lambda: Project(cfg, a.name)

    try:
        if a.cmd == "list":
            ps = list_projects(cfg)
            if not ps:
                print("no scans yet: scan capture NAME")
            for p in ps:
                st = p.status()
                flags = "".join(c if st.get(k) else "." for c, k in (("C", "captured"), ("S", "setup"),
                                                                    ("B", "built"), ("M", "measured")))
                what = ("merged " + "+".join(st["merged_from"])) if st.get("merged_from") else st.get("captured_at", "")
                print(f"  {flags}  {p.name:<20} {what}")
            print("  (C captured, S setup, B built, M measured)")
        elif a.cmd == "status":
            show_status(proj())
        elif a.cmd == "config":
            print(f"settings file: {config.PATH} ({'found' if os.path.exists(config.PATH) else 'not found, defaults'})")
            for sec, vals in cfg.items():
                print(f"[{sec}]")
                for k, v in vals.items():
                    print(f"  {k} = {v!r}")
            cal = os.path.join(ROOT, "host", "kinect_calib.json")
            print(f"Kinect calibration: {json.load(open(cal)) if os.path.exists(cal) else 'none (fx 525 assumed)'}")
        elif a.cmd in ("capture", "all"):
            p = proj()
            print(f"capturing {p.name} -> {p.path}  (about {cfg['rig']['warmup']:.0f} s warm-up first)")
            t = time.time()
            steps.capture(p, cfg, poses=a.poses, avg=a.avg, port=a.port, allow_static=a.allow_static, allow_far=a.allow_far,
                          overwrite=a.overwrite, **rep.cb())
            print(f"captured in {(time.time() - t) / 60:.1f} min")
            if a.cmd == "all":
                do_build(p, cfg, a, rep)
                do_measure(p, cfg, rep)
            show_status(p)
        elif a.cmd == "build":
            p = proj()
            do_build(p, cfg, a, rep)
            show_status(p)
        elif a.cmd == "merge":
            p = proj()
            print(f"merging {', '.join(a.sources)} -> {p.name}")
            t = time.time()
            steps.merge(p, cfg, a.sources, orient=a.orient, **rep.cb())
            print(f"merged in {time.time() - t:.0f} s")
            show_status(p)
        elif a.cmd == "delete":
            p = proj()
            if not p.exists():
                raise steps.StepFailed(f"no such scan: {p.name}")
            used = p.used_by()
            print(f"{p.name}: {p.disk_mb()} MB" + (f"; merged into {', '.join(used)} (those keep their own mesh)" if used else ""))
            if not a.yes and input("delete it for good? [y/N] ").strip().lower() not in ("y", "yes"):
                print("kept")
                return 0
            try:
                p.delete()
            except (ValueError, OSError) as e:
                raise steps.StepFailed(str(e))
            print(f"deleted {p.name}")
        elif a.cmd == "measure":
            do_measure(proj(), cfg, rep)
        elif a.cmd == "verify":
            p = proj()
            steps.verify(p, cfg, **rep.cb())
            print(f"\nerror colour map: {os.path.join(p.recon, 'refcheck.png')}")
        elif a.cmd in ("calibrate", "check"):
            p = proj()
            steps.calibrate(p, cfg, save=(a.cmd == "calibrate"), **rep.cb())
        elif a.cmd == "gui":
            from .web import serve
            serve(port=a.port, lan=a.lan, browser=not a.no_browser, host=a.host, dev=a.dev)
        elif a.cmd == "preview":
            return subprocess.call([sys.executable, os.path.join(steps.HOST, "preview.py")], cwd=steps.HOST)
        elif a.cmd == "turntable":
            port = config.find_port(cfg["rig"]["port"])
            return subprocess.call([sys.executable, os.path.join(steps.HOST, "turntable.py"), port], cwd=steps.HOST)
    except steps.StepFailed as e:
        sys.stdout.write("\n")
        print(f"error: {e}")
        return 1
    except KeyboardInterrupt:
        print("\nstopped")
        return 130
    return 0


def do_build(p, cfg, a, rep):
    if not p.status()["captured"]:
        raise steps.StepFailed(f"{p.name} has no complete capture")
    src = Project(cfg, a.axis_from) if a.axis_from else None
    print(f"building {p.name}" + (f" (axis from {src.name})" if src else ""))
    t = time.time()
    steps.build(p, cfg, axis_from=src, reuse_axis=a.reuse_axis, no_close=a.no_close, click=a.click, **rep.cb())
    print(f"built in {time.time() - t:.0f} s")


def do_measure(p, cfg, rep):
    print(f"measuring {p.name} (a few minutes on big meshes)")
    lines = []
    steps.measure(p, cfg, on_line=lines.append)
    print("\n".join("  " + l for l in lines if l.strip()))
    print(f"saved {os.path.join(p.recon, 'measure.txt')}")


if __name__ == "__main__":
    sys.exit(main())
