"""CALCE SP500: use predicted future drops to scale second-layer exchange."""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from torch import nn

import train_calce_long_history_aux as aux
from train_calce_drop_query import AUX_WEIGHT, evaluate, train


class DropExchange(nn.Module):
    def __init__(self, model: nn.Module, head: nn.Module) -> None:
        super().__init__()
        self.model = model
        self.head = head
        self.gate = nn.Linear(len(aux.HORIZONS), 2, bias=False)
        nn.init.zeros_(self.gate.weight)

    def forward(self, window: torch.Tensor, enabled: bool = True
                ) -> tuple[torch.Tensor, torch.Tensor]:
        drops: list[torch.Tensor] = []

        def read_drop(_module: nn.Module, _inputs: tuple, query: torch.Tensor) -> None:
            drops.append(self.head(query))

        def scale_exchange(_module: nn.Module, inputs: tuple,
                           outputs: tuple[torch.Tensor, torch.Tensor]
                           ) -> tuple[torch.Tensor, torch.Tensor]:
            # h_out = h_in + exchange. Modify only the exchange residual.
            fine, mid = inputs[1:3]
            shift = self.gate(drops[0]).tanh()[:, :, None, None]
            return (outputs[0] + shift[:, 0] * (outputs[0] - fine),
                    outputs[1] + shift[:, 1] * (outputs[1] - mid))

        first = self.model.cross_stage[0].W_q.register_forward_hook(read_drop)
        second = (self.model.cross_stage[1].register_forward_hook(scale_exchange)
                  if enabled else None)
        try:
            pred = self.model(window).squeeze(-1)
        finally:
            first.remove()
            if second is not None:
                second.remove()
        return pred, drops[0]


def run(seed: int, epochs: int) -> None:
    from gdn_model import build_gdn_model
    from make_figures import load_series

    tag = f"calce_drop_exchange_sp500_seed{seed}_ep{epochs}"
    out = aux.ROOT / "src" / "results" / f"{tag}.json"
    ckpt = aux.ROOT / "checkpoints" / "drop_exchange" / f"{tag}.pt"
    if out.exists() or ckpt.exists():
        raise FileExistsError(f"refusing to overwrite {tag}")
    caps, cells, test, width, sps, threshold = load_series("calce")
    if width != 64 or aux.SP not in sps or len(caps[test]) < aux.SP + aux.STEPS:
        raise ValueError("CALCE data does not match the SP500 protocol")
    lo = min(float(caps[c].min()) for c in cells)
    hi = max(float(caps[c].max()) for c in cells)
    unit = hi - lo + aux.EPS
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    base = build_gdn_model(multiscale=True, stage_query=True, input_dim=1,
                           window_size=width, output_len=1, readout="last").to(device)
    head = nn.Linear(base.cross_stage[0].W_q.out_features, len(aux.HORIZONS)).to(device)
    with torch.random.fork_rng(devices=[]):
        model = DropExchange(base, head).to(device)
    seqs = {c: torch.as_tensor((caps[c] - lo) / unit, dtype=torch.float32, device=device)
            for c in (*cells, test)}
    seq = seqs[test]
    grouped = aux.examples([*(seqs[c] for c in cells), seq[:aux.SP]], width,
                           base.branches[2].patch_size, unit)
    groups = [(x[:, -width:].contiguous(), y, d, v) for x, y, d, v in grouped]
    print(f"{test} SP{aux.SP}: {sum(len(g[1]) for g in groups)} windows; {device}; "
          f"auxiliary weight {AUX_WEIGHT}; predicted drops scale exchange 2", flush=True)
    train(model, groups, epochs, seed)
    truth = caps[test][aux.SP:aux.SP + aux.STEPS].astype(np.float64)
    outputs = {}
    for name, enabled in (("drop_exchange", True), ("link_ablation", False)):
        record = evaluate(model, seq, width, enabled, truth, lo, unit, threshold)
        outputs[name] = record
        print(name, json.dumps({k: v for k, v in record.items() if k != "pred_ah"}), flush=True)
    meta = dict(sp=aux.SP, seed=seed, epochs=epochs, test_cell=test, lo=lo, hi=hi,
                window=width, initialization="random", train_history="window",
                auxiliary_horizons=aux.HORIZONS, auxiliary_weight=AUX_WEIGHT)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    with ckpt.open("xb") as file:
        torch.save({**meta, "state_dict": model.state_dict()}, file)
    with out.open("x", encoding="utf-8") as file:
        json.dump({**meta, "models": outputs}, file, indent=2, allow_nan=False)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if args.epochs < 1 or args.seed < 1:
        parser.error("epochs and seed must be positive")
    run(args.seed, args.epochs)
