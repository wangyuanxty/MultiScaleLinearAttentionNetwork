"""Flash ELF and read clean-timed STM32F407ZGT6 benchmark directly from SRAM via SWD (pyocd)."""
from __future__ import annotations

import argparse
import struct
import subprocess
import sys
import time
from pyocd.core.helpers import ConnectHelper
from pyocd.flash.file_programmer import FileProgrammer


def find_symbol_addr(elf: str, sym: str) -> int:
    res = subprocess.run(["arm-none-eabi-nm", elf], capture_output=True, text=True, check=True)
    for line in res.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[2] == sym:
            return int(parts[0], 16)
    raise RuntimeError(f"Symbol {sym!r} not found in {elf}")


def ulp_diff(a_bits: int, b_bits: int) -> int:
    def to_ordered(u: int) -> int:
        return (0x80000000 - u) if (u & 0x80000000) else (u + 0x80000000)
    return abs(to_ordered(a_bits) - to_ordered(b_bits))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--elf", required=True)
    ap.add_argument("--host-hex", default=None)
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--clk-mhz", type=float, default=168.0)
    args = ap.parse_args()

    addr = find_symbol_addr(args.elf, "g_bench")
    print(f"[bench] {args.elf} | g_bench @ 0x{addr:08X}")

    with ConnectHelper.session_with_chosen_probe(
        target_override="stm32f407zg",
        options={"resume_on_disconnect": False},
    ) as session:
        board = session.board
        target = board.target

        target.reset_and_halt()
        # Clear any sticky FLASH_SR error flags (PGSERR/PGPERR/PGAERR/WRPERR/OPERR/EOP)
        target.write32(0x40023C0C, 0x000001F3)
        FileProgrammer(session).program(args.elf)
        # Clear mailbox before reset just in case
        target.write_memory_block32(addr, [0] * 8)
        target.reset_and_halt()
        t_start = time.perf_counter()
        target.resume()

        t_init = None
        t_done = None
        magic = 0
        while (time.perf_counter() - t_start) < args.timeout:
            m = target.read32(addr)
            now = time.perf_counter()
            if m == 0x11111111 and t_init is None:
                t_init = now
            elif m in (0xDEADBEEF, 0xBAD00001):
                magic = m
                t_done = now
                break
            time.sleep(0.005)

        if t_done is None:
            raise TimeoutError(f"Timeout after {args.timeout:.1f} s (last magic=0x{target.read32(addr):08X})")

        words = target.read_memory_block32(addr, 8)
        magic, out_bits, cycles, heap_peak, err_code, rcc_cfgr, dwt_post_init, c0_val = words
        out_f = struct.unpack("<f", struct.pack("<I", out_bits))[0]
        wall_ms = (t_done - (t_init if t_init is not None else t_start)) * 1000.0
        total_ms = (t_done - t_start) * 1000.0
        cyc_s = cycles / (args.clk_mhz * 1e6)
        wrap_period = (2 ** 32) / (args.clk_mhz * 1e6)
        wraps = max(0, round((wall_ms / 1000.0 - cyc_s) / wrap_period)) if wall_ms > 20000.0 else 0
        true_cycles = cycles + wraps * (2 ** 32)
        true_ms = true_cycles / (args.clk_mhz * 1e3)

        print(f"  magic       : 0x{magic:08X} ({'OK' if magic == 0xDEADBEEF else 'FAIL'})")
        print(f"  err_code    : 0x{err_code:08X} | rcc_cfgr : 0x{rcc_cfgr:08X} (SWS={(rcc_cfgr>>2)&3})")
        print(f"  output      : 0x{out_bits:08X} ({out_f:.9f})")
        if args.host_hex:
            h_bits = int(args.host_hex, 16)
            print(f"  ULP vs host : {ulp_diff(out_bits, h_bits)} (host=0x{h_bits:08X})")
        print(f"  cycles(raw) : {cycles:,} ({cyc_s*1000.0:.2f} ms @ {args.clk_mhz:g} MHz)")
        if wraps > 0:
            print(f"  32-bit wraps: {wraps} -> true_cycles={true_cycles:,} ({true_ms:.2f} ms)")
        print(f"  wall(init->): {wall_ms:.2f} ms | wall(reset->): {total_ms:.2f} ms | t_init_seen={t_init is not None}")
        print(f"  heap_peak   : {heap_peak:,} B ({heap_peak/1024.0:.2f} KB)")
        print(f"  c0/post_init: {c0_val} / {dwt_post_init}")


if __name__ == "__main__":
    main()
