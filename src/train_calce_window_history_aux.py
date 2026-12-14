"""Matched short-history control for auxiliary future-drop supervision."""
from __future__ import annotations

import argparse
import json

import torch

import train_calce_long_history_aux as aux


def run(seed: int, epochs: int) -> None:
    from gdn_model import build_gdn_model
    from make_figures import load_series

    tag = f"calce_window_history_aux_sp500_seed{seed}_ep{epochs}"
    out = aux.ROOT / "src" / "results" / f"{tag}.json"
    ckpt = aux.ROOT / "checkpoints" / "window_history_aux" / f"{tag}.pt"
    if out.exists() or ckpt.exists():
        raise FileExistsError(f"refusing to overwrite {tag}")
    caps, cells, test, width, sps, threshold = load_series("calce")
    if width != 64 or aux.SP not in sps or len(caps[test]) < aux.SP + aux.STEPS:
        raise ValueError("CALCE data does not match the SP500 protocol")
    lo = min(float(caps[cell].min()) for cell in cells)
    hi = max(float(caps[cell].max()) for cell in cells)
    unit = hi - lo + aux.EPS
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    model = build_gdn_model(multiscale=True, stage_query=True, input_dim=1,
                            window_size=width, output_len=1, readout="last").to(device)
    head = torch.nn.Linear(model.cross_stage[0].W_q.out_features, len(aux.HORIZONS)).to(device)
    seq = {cell: torch.as_tensor((caps[cell] - lo) / unit, dtype=torch.float32, device=device)
           for cell in (*cells, test)}
    # Keep group membership, sample order, labels and masks identical. Only
    # remove the old prefix from the query's inputs before training.
    groups = aux.examples([*(seq[cell] for cell in cells), seq[test][:aux.SP]], width,
                          model.branches[2].patch_size, unit)
    window_groups = [(x[:, -width:].contiguous(), y, drop, valid)
                     for x, y, drop, valid in groups]
    weight = 0.1
    print(f"{test} SP{aux.SP}: {sum(len(g[1]) for g in window_groups)} windows; "
          f"{device}; auxiliary weight {weight}; no history before W={width}", flush=True)
    aux.train(model, head, window_groups, width, epochs, seed, weight)
    truth = caps[test][aux.SP:aux.SP + aux.STEPS].astype("float64")
    record = aux.metrics(model, seq[test], width, False, truth, lo, unit, threshold)
    record["auxiliary_teacher"] = aux.auxiliary_metrics(model, head, seq[test], width, unit, False)
    meta = dict(sp=aux.SP, seed=seed, epochs=epochs, test_cell=test, lo=lo, hi=hi,
                window=width, initialization="random", train_history="window",
                auxiliary_horizons=aux.HORIZONS, auxiliary_weight=weight)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    with ckpt.open("xb") as file:
        torch.save({**meta, "state_dict": model.state_dict(), "auxiliary_head": head.state_dict()}, file)
    with out.open("x", encoding="utf-8") as file:
        json.dump({**meta, "models": {"window": record}}, file, indent=2, allow_nan=False)
    print(json.dumps({k: v for k, v in record.items() if k != "pred_ah"}), flush=True)
    print(f"wrote {out}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if args.epochs < 1 or args.seed < 1:
        parser.error("epochs and seed must be positive")
    run(args.seed, args.epochs)


if __name__ == "__main__":
    main()
