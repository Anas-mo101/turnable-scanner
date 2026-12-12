"""Host-side driver for the turntable firmware (Arduino Nano, serial 115200).

Usage in code:
    from turntable import Turntable
    with Turntable("/dev/ttyUSB0") as tt:
        tt.step(7.5)          # blocks until the move AND the settle time are done
        print(tt.pos())

Interactive shell (keeps ONE connection open, which matters: opening the serial
port resets the Nano and sets its position to 0):
    python3 turntable.py /dev/ttyUSB0
"""
import sys
import time

import serial


class TurntableError(RuntimeError):
    pass


class Turntable:
    def __init__(self, port, baud=115200, boot_timeout=4.0):
        self.ser = serial.Serial(port, baud, timeout=0.2)
        self.ser.dtr = True                      # opening the port resets the Nano
        self._wait_ready(boot_timeout)
        self.spr = None

    # ---- connection ----
    def _wait_ready(self, timeout):
        deadline = time.time() + timeout
        while time.time() < deadline:
            line = self.ser.readline().decode(errors="replace").strip()
            if line.startswith("READY"):
                return
        raise TurntableError("no READY banner: check port, baud rate and that the firmware is uploaded")

    def close(self):
        """Release the motor, then close. A held motor at full current heats the motor and the driver, and the
        Nano holds it from power-up, so every program that used the table lets go of it when it is done."""
        try:
            self._cmd("EN 0", timeout=1.0)       # refused while a move runs: the firmware's idle timer does it then
        except Exception:
            pass
        try:
            self.ser.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ---- protocol ----
    def _send(self, cmd):
        self.ser.reset_input_buffer()
        self.ser.write((cmd + "\n").encode())

    def _read_line(self, timeout):
        deadline = time.time() + timeout
        while time.time() < deadline:
            line = self.ser.readline().decode(errors="replace").strip()
            if line:
                return line
        raise TurntableError("timeout waiting for reply")

    def _cmd(self, cmd, timeout=3.0):
        self._send(cmd)
        line = self._read_line(timeout)
        if line.startswith("ERR"):
            raise TurntableError(f"{cmd!r}: {line}")
        return line

    def _move(self, cmd, deg_travel):
        # generous timeout: distance / slowest plausible speed + settle + margin
        timeout = abs(deg_travel) / 3.0 + 10.0
        line = self._cmd(cmd, timeout=timeout)
        if not line.startswith("DONE"):
            raise TurntableError(f"{cmd!r}: unexpected reply {line!r}")
        return float(line.split()[1])

    # ---- commands ----
    def ping(self):
        return self._cmd("PING") == "OK PONG"

    def pos(self):
        return float(self._cmd("POS?").split()[1])

    def zero(self):
        self._cmd("ZERO")

    def step(self, deg):
        """Relative move. Returns the platter angle once settled."""
        return self._move(f"STEP {deg}", deg)

    def goto(self, deg):
        """Absolute move. Returns the platter angle once settled."""
        return self._move(f"GOTO {deg}", deg - self.pos())

    def speed(self, deg_per_s):
        self._cmd(f"SPEED {deg_per_s}")

    def accel(self, deg_per_s2):
        self._cmd(f"ACCEL {deg_per_s2}")

    def settle(self, ms):
        self._cmd(f"SETTLE {int(ms)}")

    def enable(self, on=True):
        self._cmd(f"EN {1 if on else 0}")

    def idle(self, ms):
        """Release the motor this long after the last move (0 = hold forever). Needs firmware with IDLE."""
        self._cmd(f"IDLE {int(ms)}")

    def stop(self):
        self._send("STOP")
        return self._read_line(10.0)


def _shell(port):
    with Turntable(port) as tt:
        print(f"connected, position = {tt.pos():.3f} deg (0 = where it was at connect)")
        print("commands: step <deg> | goto <deg> | zero | speed <d/s> | accel <d/s2> | settle <ms> | en <0|1> | pos | quit")
        while True:
            try:
                parts = input("> ").split()
            except EOFError:
                break
            if not parts:
                continue
            c, args = parts[0].lower(), parts[1:]
            try:
                if c in ("quit", "exit", "q"):
                    break
                elif c == "pos":
                    print(f"{tt.pos():.3f}")
                elif c == "zero":
                    tt.zero(); print("zeroed")
                elif c == "en":
                    tt.enable(args[0] == "1"); print("ok")
                elif c in ("step", "goto", "speed", "accel", "settle"):
                    v = float(args[0])
                    r = getattr(tt, c)(v)
                    print(f"{r:.3f}" if r is not None else "ok")
                else:
                    print("unknown command")
            except (TurntableError, IndexError, ValueError) as e:
                print("error:", e)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python3 turntable.py /dev/ttyUSB0")
    _shell(sys.argv[1])
