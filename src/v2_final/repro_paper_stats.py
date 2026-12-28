"""Unified reproducible statistics audit script for Table 5 (PANASONIC ablation)
and Table 7 (Exp A zero-shot 5-dataset x 3-SP paired Wilcoxon + max(k*h) guard check).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, wilcoxon

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from make_figures import load_series  # noqa: E402

OUT_JSON = ROOT / "src" / "v2_final" / "results" / "paper_stats_audit.json"


def audit_exp_a() -> dict:
    d = json.loads((ROOT / "src" / "v2_final" / "results" / "exp_a_zeroshot_dual_ode.json").read_text(encoding="utf-8"))
    g_mae, gl_mae, pf_mae, m_mae, pg_mae = [], [], [], [], []
    g_ae, gl_ae, pf_ae, m_ae, pg_ae = [], [], [], [], []
    max_kh_gdn = 0.0
    max_kh_glob = 0.0
    per_ds_kh = {}

    for ds, v in d.items():
        caps, _tr, te, _w, _sps, _th = load_series(ds)
        n_te = len(caps[te])
        ds_mx = 0.0
        for sp, s in v["summary_per_sp"].items():
            g_mae.append(s["dual_gdn_fused"]["full_mae_mean"])
            gl_mae.append(s["dual_global"]["full_mae"])
            pf_mae.append(s["dual_patchformer"]["full_mae_mean"])
            m_mae.append(s["dual_mlp4"]["full_mae_mean"])
            pg_mae.append(s["pos_global"]["full_mae"])
            g_ae.append(s["dual_gdn_fused"]["ana_ae_mean"])
            gl_ae.append(s["dual_global"]["ana_ae"])
            pf_ae.append(s["dual_patchformer"]["ana_ae_mean"])
            m_ae.append(s["dual_mlp4"]["ana_ae_mean"])
            pg_ae.append(s["pos_global"]["ana_ae"])
            steps = n_te - int(sp)
            kh_gl = float(v["global_inits"]["dual"]["k"]) * steps
            max_kh_glob = max(max_kh_glob, kh_gl)
            for it in v["raw_gdn"][sp]:
                kh = float(it["k"]) * steps
                ds_mx = max(ds_mx, kh)
                max_kh_gdn = max(max_kh_gdn, kh)
        per_ds_kh[ds] = round(ds_mx, 4)

    tests = {}
    for name, xm, xa in [
        ("DualODE-Global", gl_mae, gl_ae),
        ("PosODE-Global", pg_mae, pg_ae),
        ("PF+DualODE", pf_mae, pf_ae),
        ("MLP4", m_mae, m_ae),
    ]:
        tests[name] = {
            "mae_wilcoxon_p": float(wilcoxon(g_mae, xm).pvalue),
            "mae_wins_out_of_15": int(sum(a < b for a, b in zip(g_mae, xm))),
            "ae_wilcoxon_p": float(wilcoxon(g_ae, xa).pvalue),
            "ae_wins_out_of_15": int(sum(a < b for a, b in zip(g_ae, xa))),
        }

    return {
        "wilcoxon_15_rows_descriptive": tests,
        "max_kh_gdn_test_trajectories": round(max_kh_gdn, 4),
        "max_kh_global_test_trajectories": round(max_kh_glob, 4),
        "clip_threshold": 15.0,
        "per_dataset_max_kh_gdn": per_ds_kh,
    }


def audit_panasonic_ablation() -> dict:
    import torch
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT / "src" / "probes"))
    from fast_scans import patch_gdn
    patch_gdn()
    from gdn_model import build_gdn_model
    from train_per_sp import DEV, eval_sp

    noex_path = ROOT / "src" / "results" / "per_sp_ablation_panasonic_multi_wide.json"
    if not noex_path.exists():
        return {"status": "noex_json_missing"}
    arm = json.loads(noex_path.read_text(encoding="utf-8"))
    caps, _cells, test_cell, _W, _sps, _eol = load_series("panasonic")
    caps = {c: np.asarray(caps[c], dtype=np.float32) for c in caps}
    test_cells = [test_cell] if isinstance(test_cell, str) else list(test_cell)

    main_r, noex_r = {}, {}
    per_sp = {}
    for sp in (300, 400, 500):
        noex_sp = {int(s): float(np.mean([r["MAE"] for r in rows]))
                   for s, rows in arm[str(sp)].items()}
        main_sp = {}
        for seed in range(1, 11):
            p = ROOT / "checkpoints" / "per_sp" / "panasonic" / f"SP{sp}_seed{seed}.pt"
            if not p.exists():
                continue
            ck = torch.load(p, map_location=DEV, weights_only=False)
            model = build_gdn_model(multiscale=True, stage_query=True, input_dim=1,
                                    window_size=int(ck["W"]), output_len=1, readout="last").to(DEV)
            model.load_state_dict(ck["state_dict"])
            rows = eval_sp(model, caps, test_cells, ck["lo"], ck["hi"],
                           int(ck["W"]), sp, ck["eol_ah"])
            main_sp[seed] = float(np.mean([r["MAE"] for r in rows]))
            main_r[(sp, seed)] = main_sp[seed]
            if seed in noex_sp:
                noex_r[(sp, seed)] = noex_sp[seed]
            del model
        cs = sorted(set(main_sp) & set(noex_sp))
        a = [main_sp[s] for s in cs]
        b = [noex_sp[s] for s in cs]
        per_sp[str(sp)] = {
            "main_mean": float(np.mean(a)),
            "noex_mean": float(np.mean(b)),
            "pct_change": float((np.mean(a) - np.mean(b)) / np.mean(b) * 100.0),
            "wilcoxon_p": float(wilcoxon(a, b).pvalue),
            "wins": int(sum(x < y for x, y in zip(a, b))),
            "n": len(cs),
        }

    common = sorted(set(main_r) & set(noex_r))
    wins_30 = sum(main_r[k] < noex_r[k] for k in common)
    seeds = sorted({s for _sp, s in common})
    m_seed = [float(np.mean([main_r[(sp, s)] for sp in (300, 400, 500) if (sp, s) in main_r])) for s in seeds]
    n_seed = [float(np.mean([noex_r[(sp, s)] for sp in (300, 400, 500) if (sp, s) in noex_r])) for s in seeds]
    wins_10 = sum(a < b for a, b in zip(m_seed, n_seed))
    return {
        "per_sp": per_sp,
        "n_paired_sp_seed": len(common),
        "wins_sp_seed": int(wins_30),
        "sign_test_sp_seed_p": float(binomtest(wins_30, len(common), 0.5).pvalue),
        "n_seeds": len(seeds),
        "wins_seed_avg": int(wins_10),
        "sign_test_seed_avg_p": float(binomtest(wins_10, len(seeds), 0.5).pvalue),
        "wilcoxon_seed_avg_p": float(wilcoxon(m_seed, n_seed).pvalue),
        "mean_pct_change_seed_avg": float((np.mean(m_seed) - np.mean(n_seed)) / np.mean(n_seed) * 100.0),
        "note": "Primary independent-unit test is 10-seed aggregated Wilcoxon; 30 (SP, seed) runs share the same test cell.",
    }


def main() -> None:
    out = {
        "exp_a_table7": audit_exp_a(),
        "panasonic_table5": audit_panasonic_ablation(),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
