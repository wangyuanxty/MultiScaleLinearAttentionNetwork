"""Flash (optional) and read timestamped UART output from STM32F407ZGT6 over COM3."""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
import serial


def run_pyocd(*args: str) -> None:
    cmd = [sys.executable, "-m", "pyocd", *args]
    res = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"[pyocd ERROR] cmd={' '.join(cmd)}")
        if res.stdout:
            print(res.stdout.strip())
        if res.stderr:
            print(res.stderr.strip())
        sys.exit(res.returncode)
    if res.stdout.strip():
        print(res.stdout.strip())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM3")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--elf", default=None)
    ap.add_argument("--timeout", type=float, default=45.0)
    args = ap.parse_args()

    if args.elf:
        print(f"[flash] Flashing {args.elf} ...")
        run_pyocd("flash", "-t", "stm32f407zg", args.elf)

    ser = serial.Serial(args.port, args.baud, timeout=0.05)
    try:
        ser.reset_input_buffer()
        print(f"[uart] Listening on {args.port} @ {args.baud} 8N1, resetting MCU ...")
        t_reset = time.perf_counter()
        run_pyocd("reset", "-t", "stm32f407zg")
        t_init = None
        buf = b""
        done = False
        while (time.perf_counter() - t_reset) < args.timeout:
            chunk = ser.read(256)
            if chunk:
                buf += chunk
                while b"\n" in buf:
                    raw, buf = buf.split(b"\n", 1)
                    now = time.perf_counter()
                    line = raw.decode("utf-8", errors="replace").rstrip("\r")
                    dt_r = (now - t_reset) * 1000.0
                    extra = ""
                    if "INIT_DONE" in line:
                        t_init = now
                    elif t_init is not None:
                        extra = f" (since INIT_DONE: {(now - t_init) * 1000.0:.2f} ms)"
                    print(f"[{dt_r:8.2f} ms] {line}{extra}", flush=True)
                    if any(tok in line for tok in ("CYCLES:", "INFER_FAILED", "HEAP_OVERFLOW")):
                        done = True
                        break
                if done:
                    break
        if buf:
            now = time.perf_counter()
            line = buf.decode("utf-8", errors="replace").rstrip("\r")
            print(f"[{(now - t_reset)*1000.0:8.2f} ms] (partial) {line}", flush=True)
        if not done:
            print(f"[uart] Timeout after {args.timeout:.1f} s without CYCLES/FAIL marker.")
            sys.exit(2)
    finally:
        ser.close()


if __name__ == "__main__":
    main()
