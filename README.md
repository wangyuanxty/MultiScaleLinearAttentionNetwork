# Multi-Scale Linear Attention for On-Device Battery Prognostics with Prediction Intervals

Code and verification artifacts for the accompanying paper on lithium-ion battery capacity trajectory forecasting, calibrated prediction intervals, long-horizon rollout, and microcontroller deployment.

## Overview

- **Backbone (`src/gdn_v2.py`, `src/gdn_model.py`)**: Multi-scale Gated DeltaNet-2 encoder with three parallel patch branches (`P = 2, 4, 8`) and fixed-size recurrent matrix states (`48 KB` fp32 / `24 KB` int16 across 6 layers).
- **Cross-scale exchange**: After every layer, the coarse branch's recurrent state queries the fine and mid branches via per-position softmax reweighting (`O(L)` complexity).
- **One-step trajectory protocol (`src/train_per_sp.py`)**: Per-start-point sliding-window training and evaluation in z-score standardized capacity space with L1 (MAE) loss, aligned with PatchFormer / RUL-Mamba / OmniTIEFormer conventions.
- **Uncertainty extension (`src/test_quantile_uq_seeds.py`)**: Single-pass pinball-quantile head (`P2.5 / P50 / P97.5`) paired with split conformalized quantile regression (CQR), evaluated over 10 seeds in PyTorch.
- **Long-horizon rollout extension (`src/train_state_rate_floor_v7c.py`)**: Optional cumulative capacity-loss feature ($L_t$) with lower-bounded rate modulation ($\delta_t > -1.5\ln 2$) and constant-rate increment ($\beta_t > 0$) across 6 datasets (10 seeds each) in PyTorch.
- **STM32F407ZGT6 deployment (`src/export_gdn_weights.py`, `src/gdn2_mcu_stream.c`, `src/gdn2_multiscale_stream.c`, `src/mcu_f407/`)**: Freestanding C99 implementation of the main backbone using weight-only INT8 storage (W8A32: `503.5 KB` exported header, `478.4 KB` active weights excluding unused `head_rul`), `int16` recurrent states (`24 KB`), `540,612 B` (`527.9 KB`) soft-float flash image (`535,740 B` / `523.2 KB` hard-float), `56.1 KB` peak CCM RAM heap (`~90 KB` total SRAM), and `12 ULPs` agreement with host C99 (within `4.97e-3` relative to PyTorch fp32).

## Repository Layout

```text
src/
  gdn_v2.py                     GDN2Block core (recurrence, causal Conv1D+SiLU, scan)
  gdn_model.py                  Multi-scale encoder, stage-query exchange, quantile & rollout heads
  load_datasets.py              Dataset loaders (CALCE/NASA/MIT/PANASONIC/TJU/GOTION)
  train_per_sp.py               Per-SP one-step-ahead training (z-score protocol, L1 loss)
  build_tableA_unbiased.py      Aggregates Table 2 per-SP trajectory results from checkpoints
  test_quantile_uq_seeds.py     10-seed pinball quantile training + split CQR calibration
  train_state_rate_floor_v7c.py 10-seed long-horizon rollout with cumulative loss feature
  export_gdn_weights.py         W8A32 weight export for C deployment
  gdn2_mcu.h                    MCU tensor and state struct definitions
  gdn2_mcu_stream.c             Streaming single-layer GDN-2 C99 kernel
  gdn2_multiscale_stream.c      Multi-scale encoder + stage-query C99 driver
  mcu_f407/                     STM32F407ZGT6 linker script, startup, firmware ELFs & main
  pub_figures/                  Publication figure generation scripts (Matplotlib + style)
paper/
  Multi-Scale_Linear_Attention.tex   Main LaTeX manuscript
  refs.bib                           Verified BibTeX bibliography
  tikz_pub/                          TikZ vector diagram sources (Figs. 1-2; Fig. 2 = arch + layer)
```

Upstream reference implementations (PatchFormer, RUL-Mamba, GatedDeltaNet, etc.) live outside this repository under `reference_repos/` (git-ignored).

## Setup

- Python 3.12, PyTorch >= 2.0 (CUDA optional for CPU-only evaluation).
- `pip install numpy pandas matplotlib scipy scikit-learn openpyxl h5py`
- For STM32 cross-compilation / binary inspection: `arm-none-eabi-gcc`, `arm-none-eabi-size`, `arm-none-eabi-objdump`.

## Datasets

| Dataset | Chemistry | Nominal / Test Setup | Loader Path |
|---|---|---|---|
| CALCE | LCO | CS2 prismatic cells (`CS2_35/36/37/38`) | `data/calce/` |
| NASA PCoE | LCO | B0005 / B0006 / B0007 / B0018 | `data/nasa/` |
| PANASONIC | NCA | Cylindrical cells | `data/panasonic/` |
| TJU | NCM+NCA | Batch cycling data | `reference_repos/ref_rul_mamba/Data/TJU_Data/` |
| GOTION | LFP | 27 Ah pouch/prismatic cells | `data/gotion/` |
| MIT/Stanford | LFP | Severson et al. fast-charging dataset | `data/mit_stanford/` |

## Reproduction

```bash
# Main backbone: per-SP one-step-ahead training (run from src/ so ../checkpoints resolves inside repo)
cd src && python train_per_sp.py --dataset calce --seeds 10 --start-seed 1 && cd ..

# 10-seed uncertainty quantification (pinball quantiles + split CQR)
python src/test_quantile_uq_seeds.py

# 10-seed long-horizon rollout (cumulative capacity-loss extension)
python src/train_state_rate_floor_v7c.py

# Export W8A32 weights for C / STM32F407 deployment
python src/export_gdn_weights.py --arch ms --quant int8 --from-ckpt checkpoints/per_sp/calce/SP300_seed1.pt --out src/gdn_ms_weights_q8.h
```

Checkpoints and raw experiment outputs are stored under `checkpoints/` and `results/` (or `src/results/`).

## Citation

If you use this code, please cite the accompanying paper (citation details added upon publication).
