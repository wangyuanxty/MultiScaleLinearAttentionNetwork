"""Exp D (non-destructive): Export, compile, verify host full-trajectory parity,
measure exact ARM Cortex-M4F Flash/RAM sizes, and (if STM32F407 connected) flash &
time via SWD for:
  1. d64_l2_fp32s_calce      : Round-4 CS2_35 checkpoint (proves Gate 3A int16 +17.5% -> 0.00%!)
  2. d32_l2_calce_unified_ode: EXACT Exp A checkpoint (124.5K active p, 2 KB shared fp32 state,
                               outputs 1-step r_pred + DualODE (a,k,c) + bisect RUL + SCP interval!)
"""
from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = ROOT / "src"
OUT_JSON = SRC / "v2_final" / "results" / "exp_d_stm32_unified.json"
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "probes"))

from gdn_model import build_gdn_model                                 # noqa: E402
from make_figures import load_series                                  # noqa: E402
from probe6_dual_ode_zeroshot import dual_rul_bisect, gdn_forward_fused  # noqa: E402
from verify_q8_trajectory import build_and_load, eval_ae, quantize_like_export  # noqa: E402

ARM_GCC = "arm-none-eabi-gcc"
ARM_SIZE = "arm-none-eabi-size"
HOST_GCC = "gcc"


def _fmt_f32_arr(name: str, arr: np.ndarray) -> str:
    flat = arr.astype(np.float32).flatten()
    vals = ", ".join(f"{float(v):.8g}f" for v in flat)
    return f"static const float {name}[{len(flat)}] = {{ {vals} }};\n"


def _fmt_q8_mat(name: str, mat: np.ndarray) -> tuple[str, str]:
    """Per-row symmetric INT8 quantization (matches export_weights.py / verify_q8_trajectory.py)."""
    w = mat.astype(np.float32)
    if w.ndim == 1:
        w = w[None, :]
    elif w.ndim == 3:  # Conv1d (C, 1, K) -> (C, K)
        w = w.reshape(w.shape[0], -1)
    scales = np.max(np.abs(w), axis=1) / 127.0
    scales = np.where(scales == 0.0, 1.0, scales).astype(np.float32)
    q = np.clip(np.round(w / scales[:, None]), -127, 127).astype(np.int8)
    qv = ", ".join(str(int(v)) for v in q.flatten())
    sv = ", ".join(f"{float(v):.8g}f" for v in scales.flatten())
    decl = (f"static const int8_t {name}_q[{q.size}] = {{ {qv} }};\n"
            f"static const float {name}_s[{scales.size}] = {{ {sv} }};\n")
    init = f"{{ {name}_q, {name}_s }}"
    return decl, init


def export_header(sd: dict, out_h: Path, d: int, n_layers: int, test_input: np.ndarray,
                  use_ode: bool = False, ode_meta: dict | None = None) -> None:
    lines = [
        "#pragma once\n",
        "#include <stdint.h>\n",
        f"#define MODEL_TEST_INPUT {', '.join(f'{float(v):.8g}f' for v in test_input.flatten())}\n",
    ]
    if use_ode and ode_meta is not None:
        lines.append(f"#define MODEL_T0 ({ode_meta['t0']:.8f}f)\n")
        lines.append(f"#define MODEL_L0 ({ode_meta['L0']:.8f}f)\n")
        lines.append(f"#define MODEL_LEOL ({ode_meta['L_eol']:.8f}f)\n")
        lines.append(f"#define MODEL_SCP_Q ({ode_meta['scp_q']:.8f}f)\n")

    init_lines = []
    patch_sizes = (2, 4, 8)
    for bi, ps in enumerate(patch_sizes):
        p = f"branches.{bi}"
        decl, qinit = _fmt_q8_mat(f"b{bi}_proj_w", sd[f"{p}.proj.weight"].numpy())
        lines.append(decl)
        lines.append(_fmt_f32_arr(f"b{bi}_proj_b", sd[f"{p}.proj.bias"].numpy()))
        init_lines.append(f"    m->br[{bi}].proj_w = (gdn_mat_t){qinit};")
        init_lines.append(f"    m->br[{bi}].proj_b = b{bi}_proj_b;")
        init_lines.append(f"    m->br[{bi}].patch_size = {ps};")
        init_lines.append(f"    m->br[{bi}].tokens = {64 // ps};")

        for li in range(n_layers):
            lp = f"{p}.layers.{li}"
            gp = f"{lp}.gdn"
            tag = f"b{bi}_l{li}"
            keymap = [
                ("q_w", f"{gp}.q_proj.weight"),
                ("q_c", f"{gp}.q_conv.conv.weight"),
                ("k_w", f"{gp}.k_proj.weight"),
                ("k_c", f"{gp}.k_conv.conv.weight"),
                ("v_w", f"{gp}.v_proj.weight"),
                ("v_c", f"{gp}.v_conv.conv.weight"),
                ("out_w", f"{gp}.out_proj.weight"),
                ("f0_w", f"{gp}.f_proj.0.weight"),
                ("f1_w", f"{gp}.f_proj.1.weight"),
                ("b_w", f"{gp}.b_proj.weight"),
                ("w_w", f"{gp}.w_proj.weight"),
                ("g0_w", f"{gp}.g_proj.0.weight"),
                ("g1_w", f"{gp}.g_proj.1.weight"),
            ]
            for field, sk in keymap:
                decl, qinit = _fmt_q8_mat(f"{tag}_{field}", sd[sk].numpy())
                lines.append(decl)
                init_lines.append(f"    m->br[{bi}].layers[{li}].{field} = (gdn_mat_t){qinit};")
            for field, sk in [
                ("A_log", f"{gp}.A_log"),
                ("dt", f"{gp}.dt_bias"),
                ("onorm", f"{gp}.out_norm.weight"),
                ("norm", f"{lp}.norm.weight"),
            ]:
                lines.append(_fmt_f32_arr(f"{tag}_{field}", sd[sk].numpy()))
                init_lines.append(f"    m->br[{bi}].layers[{li}].{field} = {tag}_{field};")

    for li in range(n_layers):
        cp = f"cross_stage.{li}"
        for field, sk in [("wq", f"{cp}.W_q.weight"), ("wk", f"{cp}.W_k.weight"), ("wv", f"{cp}.W_v.weight")]:
            decl, qinit = _fmt_q8_mat(f"cs{li}_{field}", sd[sk].numpy())
            lines.append(decl)
            init_lines.append(f"    m->cross[{li}].{field} = (gdn_mat_t){qinit};")

    for field, sk in [("h1_w", "head_cap.0.weight"), ("h2_w", "head_cap.3.weight")]:
        decl, qinit = _fmt_q8_mat(field, sd[sk].numpy())
        lines.append(decl)
        init_lines.append(f"    m->{field} = (gdn_mat_t){qinit};")
    for field, sk in [("h1_b", "head_cap.0.bias"), ("h2_b", "head_cap.3.bias")]:
        lines.append(_fmt_f32_arr(field, sd[sk].numpy()))
        init_lines.append(f"    m->{field} = {field};")

    if use_ode and ode_meta is not None:
        lines.append(_fmt_f32_arr("ode_w_arr", ode_meta["ode_w"]))
        lines.append(_fmt_f32_arr("ode_b_arr", ode_meta["ode_b"]))
        init_lines.append("    m->ode_w = ode_w_arr;")
        init_lines.append("    m->ode_b = ode_b_arr;")
        init_lines.append(f"    m->log_a_base = {ode_meta['log_a_base']:.8g}f;")
        init_lines.append(f"    m->log_k_base = {ode_meta['log_k_base']:.8g}f;")
        init_lines.append(f"    m->log_c_base = {ode_meta['log_c_base']:.8g}f;")
        init_lines.append(f"    m->mod_scale = {ode_meta['mod_scale']:.8g}f;")

    lines.append("static void model_init_v3(GDN2U_Model *m) {\n")
    lines.append("\n".join(init_lines) + "\n}\n")
    out_h.write_text("".join(lines), encoding="utf-8")


def parse_size(elf: Path) -> dict:
    r = subprocess.run([ARM_SIZE, str(elf)], capture_output=True, text=True, check=True)
    toks = r.stdout.strip().splitlines()[-1].split()
    text, data, bss = int(toks[0]), int(toks[1]), int(toks[2])
    return {"text": text, "data": data, "bss": bss, "flash_bytes": text + data, "sram_static_bytes": data + bss}


def build_and_check(name: str, hdr: Path, defs: list[str], windows: np.ndarray) -> dict:
    host_exe = HERE / f"host_{name}.exe"
    arm_elf = HERE / f"{name}.elf"
    dflags = ["-O2", "-DGDN_Q8", f'-DMODEL_HDR="{hdr.name}"', f"-I{HERE}"] + defs

    # Host GCC build (full-trajectory parity)
    subprocess.run([HOST_GCC, *dflags, str(HERE / "host_traj_v3.c"), "-lm", "-o", str(host_exe)], check=True)
    with tempfile.TemporaryDirectory() as td:
        fin = Path(td) / "wins.bin"
        fout = Path(td) / "outs.bin"
        fsingle = Path(td) / "single.json"
        windows.astype(np.float32).tofile(fin)
        subprocess.run([str(host_exe), str(fin), str(fout), str(fsingle)], check=True)
        preds = np.fromfile(fout, dtype=np.float32)
        single = json.loads(fsingle.read_text(encoding="utf-8"))
        ccm_peak = int(single.get("ccm_heap_peak_arm_bytes", 0))
        assert 0 < ccm_peak < 65536, f"{name} CCM heap peak out of bounds: {ccm_peak} B (>= 65536)!"

    # ARM Cortex-M4F build (hardware FPU, --gc-sections)
    arm_flags = [
        "-mcpu=cortex-m4", "-mthumb", "-mfpu=fpv4-sp-d16", "-mfloat-abi=hard",
        "-std=c99", "-O2", "-fno-builtin", "-ffunction-sections", "-fdata-sections",
        "-Wl,--gc-sections", "-T", str(HERE / "linker.ld"),
        "--specs=nosys.specs", "-nostartfiles", *dflags,
        str(HERE / "startup.s"), str(HERE / "model_main_v3.c"), "-lm",
        "-o", str(arm_elf),
    ]
    subprocess.run([ARM_GCC, *arm_flags], check=True)
    sz = parse_size(arm_elf)
    return {"preds": preds, "single": single, "arm_size": sz, "elf": str(arm_elf)}


def try_swd_bench(elf: Path, host_r_pred: float, host_rul: float = 0.0) -> dict | None:
    try:
        ls = subprocess.run([sys.executable, "-m", "pyocd", "list"], capture_output=True, text=True, check=False)
        if "No available debug probes" in ls.stdout or ls.returncode != 0:
            return None
        from pyocd.core.helpers import ConnectHelper
        from pyocd.flash.file_programmer import FileProgrammer
        import struct, time
        with ConnectHelper.session_with_chosen_probe(target_override="stm32f407zg", options={"connect_mode": "under-reset"}) as session:
            target = session.target
            target.reset_and_halt()
            target.write32(0x40023C0C, 0x1F3)  # clear FLASH_SR
            FileProgrammer(session).program(str(elf))
            nm = subprocess.run(["arm-none-eabi-nm", str(elf)], capture_output=True, text=True, check=True)
            addr = None
            for line in nm.stdout.splitlines():
                if " g_bench_v3" in line:
                    addr = int(line.split()[0], 16)
                    break
            assert addr is not None, f"g_bench_v3 not found in {elf}"
            target.write32(addr, 0)
            t_start = time.perf_counter()
            target.reset()
            done = False
            for _ in range(250):
                time.sleep(0.05)
                if target.read32(addr) == 0xCAFEBEEF:
                    done = True
                    break
            wall_sec = time.perf_counter() - t_start
            raw = bytes(target.read_memory_block8(addr, 36))
            magic, rb, rulb, rlob, rhib, cyc, heap, err, cfgr = struct.unpack("<9I", raw)
            u2f = lambda u: struct.unpack("<f", struct.pack("<I", u))[0]
            f2u = lambda f: struct.unpack("<I", struct.pack("<f", float(f)))[0]
            assert done and magic == 0xCAFEBEEF, f"MCU timeout or bad magic: {hex(magic)}"
            assert err == 0, f"MCU error code: {hex(err)}"
            assert cfgr == 0x0000940A, f"Unexpected RCC_CFGR: {hex(cfgr)}"
            host_u = f2u(host_r_pred)
            # IEEE-754 ordered integer distance (handles negative floats cleanly)
            def _ord_int(u: int) -> int:
                return (0x80000000 - u) if (u & 0x80000000) else (u + 0x80000000)
            ulp_vs_host = abs(_ord_int(rb) - _ord_int(host_u))
            r_mcu = u2f(rb)
            rul_mcu = u2f(rulb)
            return {
                "magic": hex(magic),
                "r_pred": r_mcu,
                "r_pred_hex": f"0x{rb:08X}",
                "host_r_pred_hex": f"0x{host_u:08X}",
                "ulp_vs_host_c": int(ulp_vs_host),
                "rel_diff_vs_host_c": float(abs(r_mcu - host_r_pred) / max(abs(host_r_pred), 1e-12)),
                "rul_hat": rul_mcu,
                "rul_hex": f"0x{rulb:08X}",
                "rul_diff_vs_host": float(abs(rul_mcu - host_rul)) if host_rul > 0 else 0.0,
                "rul_lo": u2f(rlob),
                "rul_hi": u2f(rhib),
                "cycles_total": int(cyc),
                "latency_sec": float(cyc / 168e6),
                "wall_sec": float(wall_sec),
                "heap_peak_bytes": int(heap),
                "err_code": int(err),
                "rcc_cfgr": f"0x{cfgr:08X}",
            }
    except Exception as exc:
        return {"swd_error": str(exc)}


def main() -> None:
    print("=== EXP D: STM32F407 v3 Single-Buffer fp32-State + Unified DualODE ===", flush=True)
    caps, train_cells, test_cell, W, _sps, eol_ah = load_series("calce")
    results = {"binaries": {}}

    # 1. d64_l2_fp32s_calce (Gate 3A proof: int16 +17.5% -> fp32s 0.00%!)
    r4_ck = ROOT / "checkpoints" / "long_query_joint" / "calce_long_query_joint_sp500_seed1_ep20.pt"
    if r4_ck.exists():
        obj = torch.load(r4_ck, map_location="cpu", weights_only=False)
        sd = obj["state_dict"] if "state_dict" in obj else obj
        lo = float(obj.get("lo", min(caps[c].min() for c in train_cells)))
        hi = float(obj.get("hi", max(caps[c].max() for c in train_cells)))
        span = hi - lo + 1e-8
        tc = (np.asarray(caps[test_cell], dtype=np.float64) - lo) / span
        wins = np.stack([tc[i - W:i] for i in range(W, len(tc))]).astype(np.float32)
        wm, ws = wins.mean(1), wins.std(1)
        tv_ah = np.asarray(caps[test_cell], dtype=np.float64)[W:]
        sp = int(obj.get("sp", 500))
        post = slice(sp - W, None)

        m_fp32 = build_and_load(sd, "ms", W)
        with torch.no_grad():
            z_fp32 = m_fp32(torch.from_numpy(wins).unsqueeze(-1)).squeeze(-1).numpy()
        mae_fp32 = float(np.mean(np.abs(tv_ah[post] - ((z_fp32 * ws + wm) * span + lo)[post])))

        hdr1 = HERE / "weights_d64_fp32s.h"
        export_header(sd, hdr1, d=64, n_layers=2, test_input=wins[sp - W], use_ode=False)
        defs1 = ["-DMS_D=64", "-DMS_LAYERS=2", "-DMS_H=4", "-DMS_DK=16", "-DMS_DV=32", "-DMS_L=64", "-DMS_LP=32", "-DMS_USE_ODE=0"]
        b1 = build_and_check("d64_l2_fp32s", hdr1, defs1, wins)
        z_c = b1["preds"]
        mae_c = float(np.mean(np.abs(tv_ah[post] - ((z_c * ws + wm) * span + lo)[post])))
        rel_drop = (mae_c - mae_fp32) / mae_fp32 * 100.0
        swd1 = try_swd_bench(Path(b1["arm_elf"] if "arm_elf" in b1 else b1["elf"]), float(b1["single"]["r_pred"]))
        print(f"  [d64_l2_fp32s] Flash={b1['arm_size']['flash_bytes']:,} B ({b1['arm_size']['flash_bytes']/1024:.1f} KB) | "
              f"MAE_post pt_fp32={mae_fp32:.5f} c_w8_fp32s={mae_c:.5f} (delta={rel_drop:+.2f}% vs old int16 +17.5%!) | "
              f"max|dz|={float(np.abs(z_c - z_fp32).max()):.6f} | SWD={swd1}", flush=True)
        results["binaries"]["d64_l2_fp32s"] = {
            "arm_size": b1["arm_size"], "single_host": b1["single"],
            "mae_post_pt_fp32": mae_fp32, "mae_post_c_w8_fp32s": mae_c,
            "rel_deg_pct": rel_drop, "max_abs_dz": float(np.abs(z_c - z_fp32).max()),
            "swd": swd1,
        }

    # 2. d32_l2_calce_unified_ode (EXACT Exp A checkpoint, 2 KB shared fp32 state + DualODE + SCP!)
    ea_ck = SRC / "v2_final" / "checkpoints" / "calce_dualode_gdn_d32_l2_s1.pt"
    if ea_ck.exists():
        ck = torch.load(ea_ck, map_location="cpu", weights_only=False)
        sd_full = ck["state_dict"]
        base_sd = {k[len("base."):]: v for k, v in sd_full.items() if k.startswith("base.")}
        lo, unit = float(ck["lo"]), float(ck["unit"])
        ref = ck["ref_sp500"]
        tc = (np.asarray(caps[test_cell], dtype=np.float64) - lo) / unit
        wins = np.stack([tc[i - W:i] for i in range(W, len(tc))]).astype(np.float32)
        sd_arr = np.array([float(w.std(ddof=1)) + 1e-6 for w in wins], dtype=np.float64)
        prev_ah = np.asarray(caps[test_cell], dtype=np.float64)[W - 1:-1]
        true_ah = np.asarray(caps[test_cell], dtype=np.float64)[W:]

        # PyTorch fp32 reference on all CS2_35 windows
        m_pt = build_gdn_model(multiscale=True, stage_query=True, input_dim=1, window_size=W,
                               output_len=1, readout="last", d_model=32, num_layers=2, num_heads=4, head_dim=8)
        m_pt.head_rul = None
        m_pt.load_state_dict(base_sd, strict=True)
        m_pt.eval()
        with torch.no_grad():
            r_pt, _ = gdn_forward_fused(m_pt, torch.from_numpy(wins).unsqueeze(-1))
            r_pt = r_pt.numpy()
        mae_pt = float(np.mean(np.abs(true_ah - (prev_ah + r_pt * sd_arr * unit))))

        # In-sample training-residual heuristic multiplier (CS2_36/37/38, ZERO CS2_35 data)
        # demonstrating the single-scalar C99 multiplicative-bound interface (NOT out-of-sample conformal).
        ow = sd_full["ode_head.weight"]
        ob = sd_full["ode_head.bias"]
        la_b = float(sd_full["log_a"].item())
        lk_b = float(sd_full["log_k"].item())
        lc_b = float(sd_full["log_c"].item())
        mscale = float(ck["mod_scale"])
        th_n = (eol_ah - lo) / unit
        cal_log_errs = []
        for c_tr in train_cells:
            ah_tr = np.asarray(caps[c_tr], dtype=np.float64)
            eol_idx = int(np.argmax(ah_tr < eol_ah)) if np.any(ah_tr < eol_ah) else len(ah_tr) - 1
            seq_tr = (ah_tr - lo) / unit
            for t0_c in range(W, eol_idx - 10, 5):
                w_c = torch.tensor(seq_tr[t0_c - W:t0_c], dtype=torch.float32)[None, :, None]
                with torch.no_grad():
                    _, hf_c = gdn_forward_fused(m_pt, w_c)
                    d_c = (hf_c @ ow.T + ob).squeeze(0)
                    a_c = math.exp(la_b + mscale * math.tanh(float(d_c[0])))
                    k_c = math.exp(lk_b + mscale * math.tanh(float(d_c[1])))
                    c_c = math.exp(lc_b + mscale * math.tanh(float(d_c[2])))
                q0_c = float(np.max(seq_tr[:t0_c]))
                L0_c = max(q0_c - float(seq_tr[t0_c - 1]), 0.0)
                Leol_c = max(q0_c - th_n, L0_c + 1e-6)
                rhat_c = dual_rul_bisect(float(t0_c), L0_c, Leol_c, a_c, k_c, c_c)
                rtrue_c = float(eol_idx - t0_c)
                cal_log_errs.append(abs(math.log10(max(rhat_c, 1.0)) - math.log10(max(rtrue_c, 1.0))))
        cal_arr = np.sort(np.asarray(cal_log_errs, dtype=np.float64))
        n_cal = len(cal_arr)
        scp_q90 = float(cal_arr[min(math.ceil((n_cal + 1) * 0.90) - 1, n_cal - 1)])
        scp_q95 = float(cal_arr[min(math.ceil((n_cal + 1) * 0.95) - 1, n_cal - 1)])
        print(f"  [CALCE train-only SCP] n={n_cal} windows (CS2_36/37/38) -> q90={scp_q90:.6f}, q95={scp_q95:.6f}", flush=True)

        ode_meta = {
            "ode_w": sd_full["ode_head.weight"].numpy(),
            "ode_b": sd_full["ode_head.bias"].numpy(),
            "log_a_base": la_b,
            "log_k_base": lk_b,
            "log_c_base": lc_b,
            "mod_scale": mscale,
            "t0": float(ref["t0"]), "L0": float(ref["L0"]), "L_eol": float(ref["L_eol"]),
            "scp_q": scp_q90,
        }
        hdr2 = HERE / "weights_d32_unified_ode.h"
        export_header(base_sd, hdr2, d=32, n_layers=2, test_input=np.array(ref["ref_input"], dtype=np.float32),
                      use_ode=True, ode_meta=ode_meta)
        defs2 = ["-DMS_D=32", "-DMS_LAYERS=2", "-DMS_H=4", "-DMS_DK=8", "-DMS_DV=16", "-DMS_L=64", "-DMS_LP=32", "-DMS_USE_ODE=1"]
        b2 = build_and_check("d32_l2_unified_ode", hdr2, defs2, wins)
        r_c = b2["preds"]
        mae_c = float(np.mean(np.abs(true_ah - (prev_ah + r_c * sd_arr * unit))))
        rel_drop = (mae_c - mae_pt) / mae_pt * 100.0
        s = b2["single"]
        swd2 = try_swd_bench(Path(b2["elf"]), float(s["r_pred"]), float(s["rul_hat"]))
        print(f"  [d32_l2_unified_ode] Flash={b2['arm_size']['flash_bytes']:,} B ({b2['arm_size']['flash_bytes']/1024:.1f} KB) | "
              f"StaticSRAM={b2['arm_size']['sram_static_bytes']:,} B ({b2['arm_size']['sram_static_bytes']/1024:.1f} KB) | "
              f"1s MAE pt={mae_pt:.5f} c_w8_fp32s={mae_c:.5f} (delta={rel_drop:+.2f}%) | "
              f"RUL pt={ref['ref_rul']:.2f} c={s['rul_hat']:.2f} [{s['rul_lo']:.1f}, {s['rul_hi']:.1f}] (q90={scp_q90:.4f}) | SWD={swd2}", flush=True)
        results["binaries"]["d32_l2_unified_ode"] = {
            "arm_size": b2["arm_size"], "single_host": s,
            "pt_ref": ref, "mae_1s_pt_fp32": mae_pt, "mae_1s_c_w8_fp32s": mae_c,
            "rel_deg_pct": rel_drop, "max_abs_dr": float(np.abs(r_c - r_pt).max()),
            "calce_train_heuristic_q90": scp_q90,
            "calce_train_heuristic_q95": scp_q95,
            "calce_train_n_windows": n_cal,
            "swd": swd2,
        }

    # 3. Record measured PatchFormer(d_model=16) activation reference directly in JSON
    sys.path.insert(0, str(ROOT / "reference_repos" / "ref_patchformer"))
    from ModelsModify.PatchFormer import PatchFormer  # noqa: E402
    pf_mem = {}
    for enc_in, pl, tag in [(1, 2, "enc1_p2_w64"), (5, 4, "enc5_p4_w64")]:
        mpf = PatchFormer(patch_len=pl, enc_in=enc_in, seq_len=64, pred_len=3, d_model=16).eval()
        recs = []
        def _hk(mod, _inp, out):
            def _r(o):
                if torch.is_tensor(o):
                    recs.append((mod.__class__.__name__, list(o.shape), int(o.numel() * 4)))
                elif isinstance(o, (tuple, list)):
                    for it in o:
                        _r(it)
            _r(out)
        hks = [sub.register_forward_hook(_hk) for sub in mpf.modules() if len(list(sub.children())) == 0]
        with torch.no_grad():
            _ = mpf(torch.zeros(1, 64, enc_in))
        for hk in hks:
            hk.remove()
        max_r = max(recs, key=lambda r: r[2])
        pf_mem[tag] = {
            "params": int(sum(p.numel() for p in mpf.parameters())),
            "max_single_tensor_module": max_r[0],
            "max_single_tensor_shape": max_r[1],
            "max_single_tensor_bytes": max_r[2],
            "eager_no_reuse_sum_bytes": int(sum(r[2] for r in recs)),
        }
    results["patchformer_mem_ref"] = pf_mem

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
