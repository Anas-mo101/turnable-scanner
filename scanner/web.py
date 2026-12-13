"""Web interface for the turntable scanner:  ./scan gui   (then http://localhost:8080)

One job runs at a time (capture, build, merge, measure, calibrate, check), in a thread that calls scanner.steps; the
page polls /api/state.  The live view is a child process (host/stream.py) relayed as MJPEG; it and the turntable
connection are released before a capture, because only one program can hold the Kinect or the serial port.
"""
import json
import os
import signal
import struct
import subprocess
import sys
import threading
import time
import traceback

from flask import Flask, Response, abort, jsonify, request, send_from_directory
from werkzeug.utils import safe_join

from . import ROOT, config, steps
from .project import Project, list_projects

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")


# ------------------------------------------------------------------------------------------------ live view
class Live:
    """One stream.py process shared by all viewers; stopped when nobody watches or a capture needs the Kinect."""

    def __init__(self):
        self.lock = threading.Lock()
        self.proc = None
        self.frame = None
        self.seq = 0
        self.last_view = 0.0
        self.error = None

    def _reader(self, proc):
        try:
            while proc.poll() is None:
                head = proc.stdout.read(4)
                if len(head) < 4:
                    break
                n = struct.unpack(">I", head)[0]
                data = proc.stdout.read(n)
                with self.lock:
                    self.frame, self.seq = data, self.seq + 1
                if time.time() - self.last_view > 6:            # nobody watching
                    break
        finally:
            self.stop(proc)

    def start(self):
        with self.lock:
            if self.proc and self.proc.poll() is None:
                return
            self.frame, self.error = None, None
            self.proc = subprocess.Popen([sys.executable, "-u", os.path.join(steps.HOST, "stream.py")],
                                         cwd=steps.HOST, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                         start_new_session=True)
            threading.Thread(target=self._reader, args=(self.proc,), daemon=True).start()

    def stop(self, proc=None):
        with self.lock:
            p = proc or self.proc
            if p and p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGINT)
                    p.wait(timeout=4)
                except Exception:
                    os.killpg(p.pid, signal.SIGKILL)
            if p is self.proc:
                self.proc = None

    def running(self):
        return self.proc is not None and self.proc.poll() is None

    def mjpeg(self):
        self.last_view = time.time()
        self.start()
        seen = -1
        t0 = time.time()
        while True:
            self.last_view = time.time()
            with self.lock:
                f, s = self.frame, self.seq
            if f is not None and s != seen:
                seen = s
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + f + b"\r\n"
            elif not self.running() and time.time() - t0 > 3:
                return
            time.sleep(0.04)


# ------------------------------------------------------------------------------------------------ turntable
class Table:
    """Keeps the serial connection open between jog commands (opening it resets the Nano: ~2 s)."""

    def __init__(self, cfg):
        self.cfg, self.tt, self.lock = cfg, None, threading.Lock()

    def get(self):
        if self.tt is None:
            sys.path.insert(0, steps.HOST)
            from turntable import Turntable
            self.tt = Turntable(config.find_port(self.cfg["rig"]["port"]))
            self.tt.speed(self.cfg["rig"]["speed"])
        return self.tt

    def release(self):
        with self.lock:
            if self.tt is not None:
                try:
                    self.tt.close()
                finally:
                    self.tt = None


# ------------------------------------------------------------------------------------------------ jobs
class Jobs:
    def __init__(self):
        self.lock = threading.Lock()
        self.job = None
        self.proc = None
        self.n = 0

    def busy(self):
        return self.job is not None and self.job["status"] == "running"

    def start(self, kind, scan, fn):
        with self.lock:
            if self.busy():
                return None
            self.n += 1
            self.job = {"id": self.n, "kind": kind, "scan": scan, "status": "running", "progress": 0.0,
                        "text": "starting", "lines": [], "started": time.time(), "ended": None, "error": None}
            job = self.job

        def on_line(line):
            job["lines"] = (job["lines"] + [line])[-400:]

        def on_progress(frac, text):
            job["progress"], job["text"] = frac, text

        def on_start(proc):
            self.proc = proc

        def run():
            try:
                fn(on_line=on_line, on_progress=on_progress, on_start=on_start)
                job["status"], job["progress"] = "done", 1.0
            except steps.StepFailed as e:
                job["status"] = "stopped" if job.get("stop") else "failed"
                job["error"] = "stopped by user" if job.get("stop") else str(e)
            except SystemExit as e:
                job["status"], job["error"] = "failed", str(e)
            except Exception as e:                                   # a bug: keep the server alive, show it
                job["status"], job["error"] = "failed", f"{e}\n{traceback.format_exc()}"
            finally:
                job["ended"] = time.time()
                self.proc = None

        threading.Thread(target=run, daemon=True).start()
        return job

    def stop(self):
        if self.busy() and self.proc is not None:
            self.job["stop"] = True
            try:
                os.killpg(self.proc.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
            return True
        return False


# ------------------------------------------------------------------------------------------------ app
def create_app():
    cfg = config.load()
    app = Flask(__name__, static_folder=STATIC, static_url_path="/static")
    live, table, jobs = Live(), Table(cfg), Jobs()

    def project(name):
        try:
            return Project(cfg, name)
        except SystemExit as e:
            abort(400, str(e))

    def scan_info(p):
        st = p.status()
        st["files"] = {k: os.path.exists(os.path.join(p.recon, k)) for k in ("mesh.stl", "mesh_open.stl", "preview.png")}
        st["thumb"] = os.path.exists(p.file("color_000.png"))
        return st

    @app.get("/")
    def index():
        return send_from_directory(STATIC, "index.html")

    @app.get("/api/state")
    def state():
        j = jobs.job
        job = None
        if j:
            job = {k: v for k, v in j.items() if k != "lines"}
            job["lines"] = j["lines"][-60:]
            job["elapsed"] = (j["ended"] or time.time()) - j["started"]
        return jsonify(job=job, live=live.running(), scans=[scan_info(p) for p in list_projects(cfg)])

    @app.get("/api/scans/<name>")
    def scan(name):
        p = project(name)
        if not p.exists():
            abort(404)
        info = scan_info(p)
        mt = os.path.join(p.recon, "measure.txt")
        info["measure"] = open(mt).read() if os.path.exists(mt) else None
        info["verify"] = None                        # the accuracy report, unless the mesh was rebuilt after it
        rj, mo = os.path.join(p.recon, "refcheck.json"), os.path.join(p.recon, "mesh_open.stl")
        if os.path.exists(rj) and os.path.exists(mo) and os.path.getmtime(rj) >= os.path.getmtime(mo):
            try:
                with open(rj) as fh:
                    info["verify"] = json.load(fh)
            except ValueError:
                pass
        info["size_mb"] = p.disk_mb()
        info["used_by"] = p.used_by()
        info["logs"] = sorted(os.listdir(p.logs)) if os.path.isdir(p.logs) else []
        return jsonify(info)

    @app.delete("/api/scans/<name>")
    def delete_scan(name):
        p = project(name)
        if not p.exists():
            abort(404)
        if jobs.busy():
            return jsonify(error="a job is running: wait for it to finish or stop it first"), 409
        try:
            p.delete()
        except (ValueError, OSError) as e:
            return jsonify(error=str(e)), 400
        return jsonify(deleted=name)

    @app.get("/files/<name>/<path:rel>")
    def files(name, rel):
        p = project(name)
        full = safe_join(p.path, rel)
        if full is None or not os.path.isfile(full):
            abort(404)
        dl = request.args.get("download") is not None
        return send_from_directory(p.path, rel, as_attachment=dl, download_name=f"{name}_{os.path.basename(rel)}",
                                   max_age=0)

    def start_job(kind, name, fn, needs_hw=False):
        if jobs.busy():
            return jsonify(error="another job is running"), 409
        if needs_hw:
            live.stop()
            table.release()
        job = jobs.start(kind, name, fn)
        return jsonify(job={k: v for k, v in job.items() if k != "lines"})

    @app.post("/api/scans/<name>/<action>")
    def action(name, action):
        p = project(name)
        o = request.get_json(silent=True) or {}
        if action == "capture" or action == "all":
            def fn(**cb):
                steps.capture(p, cfg, poses=o.get("poses"), avg=o.get("avg"), overwrite=bool(o.get("overwrite")),
                              allow_static=bool(o.get("allow_static")),
                              allow_far=bool(o.get("allow_far")), **cb)
                if action == "all":
                    steps.build(p, cfg, **cb)
                    steps.measure(p, cfg, **cb)
            return start_job(action, name, fn, needs_hw=True)
        if not p.exists():
            abort(404)
        if action == "build":
            axis_from = project(o["axis_from"]) if o.get("axis_from") else None
            return start_job("build", name, lambda **cb: steps.build(
                p, cfg, reuse_axis=bool(o.get("reuse_axis")), axis_from=axis_from, **cb))
        if action == "measure":
            return start_job("measure", name, lambda **cb: steps.measure(p, cfg, **cb))
        if action == "verify":
            return start_job("verify", name, lambda **cb: steps.verify(p, cfg, **cb))
        if action in ("calibrate", "check"):
            return start_job(action, name, lambda **cb: steps.calibrate(p, cfg, save=(action == "calibrate"), **cb))
        abort(404)

    @app.post("/api/merge")
    def merge():
        o = request.get_json(silent=True) or {}
        out = project(str(o.get("name", "")))
        sources = [str(n) for n in o.get("sources", [])]
        orient = o.get("orient", "any")
        if len(sources) < 2 or len(set(sources)) != len(sources) or orient not in ("same", "any"):
            return jsonify(error="pick two or more different scans"), 400
        for n in sources:
            if not project(n).exists():
                abort(404)
        return start_job("merge", out.name, lambda **cb: steps.merge(out, cfg, sources, orient=orient, **cb))

    @app.post("/api/job/stop")
    def stop():
        return jsonify(stopped=jobs.stop())

    @app.get("/api/live.mjpg")
    def live_stream():
        if jobs.busy() and jobs.job["kind"] in ("capture", "all"):
            abort(409, "capture running")
        return Response(live.mjpeg(), mimetype="multipart/x-mixed-replace; boundary=frame",
                        headers={"Cache-Control": "no-store"})

    @app.post("/api/live/stop")
    def live_stop():
        live.stop()
        return jsonify(ok=True)

    @app.post("/api/turntable")
    def turntable():
        if jobs.busy() and jobs.job["kind"] in ("capture", "all"):
            return jsonify(error="capture running"), 409
        o = request.get_json(silent=True) or {}
        try:
            with table.lock:
                tt = table.get()
                cmd = o.get("cmd")
                if cmd == "step":
                    tt.step(float(o["deg"]))
                elif cmd == "goto":
                    tt.goto(float(o["deg"]))
                elif cmd == "zero":
                    tt.zero()
                return jsonify(pos=tt.pos())
        except SystemExit as e:
            return jsonify(error=str(e)), 503
        except Exception as e:
            table.tt = None
            return jsonify(error=f"turntable: {e}"), 503

    @app.post("/api/release")
    def release():
        live.stop()
        table.release()
        return jsonify(ok=True)

    app.config["live"], app.config["table"] = live, table
    return app


def serve(port=8080, lan=False, browser=True, host=None, dev=False):
    """dev: restart the server when a file in scanner/ changes (a running job is lost on restart; the host/
    scripts need no reload, each job starts them fresh, and the page files are read on every request)."""
    import atexit
    app = create_app()
    host = host or ("0.0.0.0" if lan else "127.0.0.1")
    url = f"http://localhost:{port}"
    reloaded = os.environ.get("WERKZEUG_RUN_MAIN") == "true"     # set in the reloader's child process
    if not reloaded:
        print(f"turntable scanner interface: {url}" + ("  (also on your network, no password)" if lan else "")
              + ("  [dev: reloads on code changes]" if dev else ""))
        if browser:
            import webbrowser
            threading.Timer(1.0, lambda: webbrowser.open(url)).start()

    def cleanup():                         # also runs when the reloader restarts us: free the Kinect and the port
        app.config["live"].stop()
        app.config["table"].release()
    atexit.register(cleanup)
    signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))        # docker stop: run the cleanup too
    app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0 if dev else None
    app.run(host=host, port=port, threaded=True, use_reloader=dev, use_debugger=False,
            extra_files=None, reloader_type="stat")
