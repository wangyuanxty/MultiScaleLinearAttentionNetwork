"""Gate 3A: Full-trajectory accuracy comparison of PyTorch fp32 vs C99 W8A32+int16 state."""
from __future__ import annotations

import pathlib
import subprocess
import sys
import tempfile
import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from verify_q8_trajectory import build_and_load, eval_ae, quantize_like_export  # noqa: E402
from make_figures import load_series  # noqa: E402

TARGET_A0 = 1.9625815  # branches.0.layers.0.gdn.A_log[0] from src/gdn_ms_weights_q8.h


def find_matching_ckpt() -> pathlib.Path:
    for p in sorted((ROOT / "checkpoints").rglob("*.pt")):
        try:
            obj = torch.load(p, map_location="cpu", weights_only=False)
            sd = obj["state_dict"] if (isinstance(obj, dict) and "state_dict" in obj) else obj
            if isinstance(sd, dict) and "branches.0.layers.0.gdn.A_log" in sd:
                val = float(sd["branches.0.layers.0.gdn.A_log"].flatten()[0].item())
                if abs(val - TARGET_A0) < 1e-5:
                    return p
        except Exception:
            continue
    raise FileNotFoundError(f"No checkpoint matching A_log[0]={TARGET_A0}")


def main() -> None:
    exe = HERE / "host_traj_v2.exe"
    if not exe.exists():
        raise FileNotFoundError(f"Build {exe} first with gcc -O2 -DGDN_Q8 -Isrc")

    ckpt = find_matching_ckpt()
    print(f"Matched checkpoint : {ckpt.relative_to(ROOT)}")

    obj = torch.load(ckpt, map_location="cpu", weights_only=False)
    wrapped = isinstance(obj, dict) and "state_dict" in obj
    sd = obj["state_dict"] if wrapped else obj
    W = int(obj.get("W", 64)) if wrapped else 64
    sp = int(obj.get("sp", 300)) if wrapped else 300

    caps, train_cells, test_cell, _W, _sps, eol_ah = load_series("calce")
    if wrapped and "lo" in obj and "hi" in obj:
        lo, hi = float(obj["lo"]), float(obj["hi"])
    else:
        all_tr = np.concatenate([caps[c] for c in train_cells])
        lo, hi = float(all_tr.min()), float(all_tr.max())
    span = hi - lo + 1e-8
    tc = (np.asarray(caps[test_cell], dtype=np.float64) - lo) / span
    eol_n = (eol_ah - lo) / span
    tv = tc[W:]
    tv_ah = np.asarray(caps[test_cell], dtype=np.float64)[W:]

    windows = np.stack([tc[i - W:i] for i in range(W, len(tc))]).astype(np.float32)
    w_mean = windows.mean(axis=1)
    w_std = windows.std(axis=1)

    # PyTorch fp32 and PyTorch W8 (fp32 state)
    preds_z = {}
    for label, st in (("pt_fp32", sd), ("pt_w8_fp32s", quantize_like_export(sd, 8))):
        m = build_and_load(st, "ms", W)
        with torch.no_grad():
            z = m(torch.from_numpy(windows).unsqueeze(-1)).squeeze(-1).numpy()
        preds_z[label] = z

    # C99 W8A32 + int16 state (rank-1 zero-VLA)
    with tempfile.TemporaryDirectory() as td:
        fin = pathlib.Path(td) / "wins.bin"
        fout = pathlib.Path(td) / "outs.bin"
        windows.tofile(fin)
        res = subprocess.run([str(exe), str(fin), str(fout)], capture_output=True, text=True, check=True)
        print(res.stdout.strip())
        preds_z["c_w8_i16s"] = np.fromfile(fout, dtype=np.float32)

    print(f"Test cell          : {test_cell} | len={len(tc)} | W={W} | SP={sp} | post-SP={len(tc)-sp} windows")
    print(f"Norm lo/hi/span    : {lo:.5f} / {hi:.5f} / {span:.5f} Ah | EOL={eol_ah:.2f} Ah\n")

    print("--- Full trajectory (cycles W..end) & Post-SP (cycles SP..end) ---")
    print(f"{'Variant':<14} {'MAE_all(Ah)':>12} {'MAE_post(Ah)':>13} {'RMSE_post':>10} {'R2_post':>9} {'AE(cyc)':>8}")
    post = slice(sp - W, None)
    preds_ah = {}
    for label in ("pt_fp32", "pt_w8_fp32s", "c_w8_i16s"):
        pn = preds_z[label] * w_std + w_mean
        pah = pn * span + lo
        preds_ah[label] = pah
        mae_all = float(np.mean(np.abs(tv_ah - pah)))
        err_p = tv_ah[post] - pah[post]
        mae_p = float(np.mean(np.abs(err_p)))
        rmse_p = float(np.sqrt(np.mean(err_p ** 2)))
        r2_p = float(1.0 - np.sum(err_p ** 2) / np.sum((tv_ah[post] - tv_ah[post].mean()) ** 2))
        _, aes = eval_ae(pn, tv, eol_n, (sp,), W)
        print(f"{label:<14} {mae_all:>12.5f} {mae_p:>13.5f} {rmse_p:>10.5f} {r2_p:>9.5f} {aes[0]:>8.2f}")

    diff_z = np.abs(preds_z["c_w8_i16s"] - preds_z["pt_fp32"])
    diff_ah = np.abs(preds_ah["c_w8_i16s"] - preds_ah["pt_fp32"])
    print(f"\nC (W8+int16) vs PyTorch fp32 (all {len(diff_z)} windows):")
    print(f"  |Δz|   mean={diff_z.mean():.6f}, p95={np.percentile(diff_z,95):.6f}, max={diff_z.max():.6f}")
    print(f"  |ΔAh|  mean={diff_ah.mean():.6f} Ah, p95={np.percentile(diff_ah,95):.6f} Ah, max={diff_ah.max():.6f} Ah")


if __name__ == "__main__":
    main()
