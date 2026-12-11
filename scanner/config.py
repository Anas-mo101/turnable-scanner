"""Settings: built-in defaults, overridden by scanner.toml in the repository root."""
import copy
import os
import tomllib

from . import ROOT

PATH = os.path.join(ROOT, "scanner.toml")

DEFAULTS = {
    "paths": {"scans": "scans"},
    "rig": {"port": "auto", "poses": 72, "avg": 5, "warmup": 45.0, "settle": 500, "speed": 15.0},
    "sheet": {"print_scale": 1.01, "disc": 200.0, "marker": 35.0, "count": 6},
    "build": {"voxel_mm": 1.0, "trunc": 3.0, "grazing": 0.25, "close": "poisson", "base": "cut"},
}


def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load(path=PATH):
    cfg = DEFAULTS
    if os.path.exists(path):
        with open(path, "rb") as f:
            cfg = _merge(DEFAULTS, tomllib.load(f))
    cfg = copy.deepcopy(cfg)
    cfg["paths"]["scans_abs"] = os.path.join(ROOT, cfg["paths"]["scans"])
    return cfg


def find_port(setting="auto"):
    """The serial port of the turntable: the configured one, or the only USB serial device present."""
    import glob
    if setting and setting != "auto":
        return setting
    ports = sorted(glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*"))
    if len(ports) == 1:
        return ports[0]
    if not ports:
        raise SystemExit("no turntable found (no /dev/ttyUSB* or /dev/ttyACM*): is the Nano plugged in?")
    raise SystemExit(f"several serial ports {ports}: set rig.port in scanner.toml")
