"""One folder per scan (scans/NAME) and its state, read from the files in it."""
import glob
import json
import os
import re
import shutil
import time

NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


class Project:
    def __init__(self, cfg, name):
        if not NAME_RE.match(name):
            raise SystemExit(f"bad scan name {name!r}: use letters, digits, '-', '_' or '.'")
        self.cfg, self.name = cfg, name
        self.path = os.path.join(cfg["paths"]["scans_abs"], name)
        self.recon = os.path.join(self.path, "recon")
        self.logs = os.path.join(self.path, "logs")

    def file(self, *parts):
        return os.path.join(self.path, *parts)

    def exists(self):
        return os.path.isdir(self.path)

    def disk_mb(self):
        total = 0
        for d, _, fs in os.walk(self.path):
            total += sum(os.path.getsize(os.path.join(d, f)) for f in fs if os.path.isfile(os.path.join(d, f)))
        return round(total / 1e6, 1)

    def delete(self):
        """Remove the scan folder. Only a real folder directly inside the scans directory is ever removed
        (a symlink or anything that resolves elsewhere is refused)."""
        root = os.path.realpath(self.cfg["paths"]["scans_abs"])
        target = os.path.realpath(self.path)
        if not os.path.isdir(self.path) or os.path.islink(self.path) or os.path.dirname(target) != root:
            raise ValueError(f"{self.name}: not a scan folder inside {root}")
        shutil.rmtree(target)

    def used_by(self):
        """Merged scans that were made from this one."""
        return [p.name for p in list_projects(self.cfg) if self.name in p.status().get("merged_from", [])]

    def status(self):
        """What has been done, derived from the files (so it is right whichever tool made them)."""
        st = {"name": self.name, "path": self.path, "captured": False, "setup": False, "built": False,
              "measured": False}
        meta = self.file("meta.json")
        if os.path.exists(meta):
            m = json.load(open(meta))
            frames = len(glob.glob(self.file("depth_*.png")))
            st.update(captured=frames >= m.get("poses", 1), poses=m.get("poses"), frames=frames,
                      captured_at=time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(meta))))
        if os.path.exists(self.file("setup.json")):
            st["setup"] = True
            st["setup_source"] = json.load(open(self.file("setup.json"))).get("source", "clicks")
        mesh = os.path.join(self.recon, "mesh.stl")
        if os.path.exists(mesh) and os.path.exists(os.path.join(self.recon, "mesh_open.stl")):
            st["built"] = True
            st["built_at"] = time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(mesh)))
            ax = os.path.join(self.recon, "axis.json")
            if os.path.exists(ax):
                a = json.load(open(ax))
                st["axis_fit_mm"] = a.get("residual_mm_after")
                st["fx"] = a.get("intrinsics", {}).get("fx")
        mj = os.path.join(self.recon, "merge.json")
        if os.path.exists(mj):
            try:
                rep = json.load(open(mj))
                st["merged_from"] = [i["name"] for i in rep["inputs"]]
                st["merge"] = rep
            except (ValueError, KeyError):
                pass
        st["measured"] = os.path.exists(os.path.join(self.recon, "measure.txt"))
        return st


def list_projects(cfg):
    root = cfg["paths"]["scans_abs"]
    if not os.path.isdir(root):
        return []
    names = [d for d in sorted(os.listdir(root)) if os.path.isdir(os.path.join(root, d)) and NAME_RE.match(d)]
    return [Project(cfg, n) for n in names]
