"""Tightly crop and color-balance cortexm4_front.jpg into paper/cortexm4_cropped.jpg."""
from __future__ import annotations

import pathlib
import numpy as np
from PIL import Image, ImageEnhance

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "paper" / "cortexm4_front.jpg"
DST = ROOT / "paper" / "cortexm4_cropped.jpg"
PREV = pathlib.Path(
    r"C:\Users\evari\.gemini\antigravity\brain\da22a052-ffd8-4bea-aa13-e5886191fd5e\scratch\fig_previews\cortexm4_cropped.jpg"
)


def main() -> None:
    im = Image.open(SRC).convert("RGB")
    w, h = im.size

    # Tight crop around the navy PCB & outer connectors (removes desk shadow & left jumper cables)
    x0, y0, x1, y1 = 141, 114, 1762, 1106

    print(f"Original: {w}x{h} -> Tight PCB crop box: ({x0}, {y0}, {x1}, {y1}) size={x1-x0}x{y1-y0}")
    cropped = im.crop((x0, y0, x1, y1))

    # Gentle studio white-balance neutralization (reduce warm tungsten yellow cast slightly)
    c_arr = np.asarray(cropped, dtype=np.float32)
    c_arr[:, :, 0] *= 0.96  # slight R pull-back
    c_arr[:, :, 2] *= 1.04  # slight B lift for clean cool-neutral PCB tone
    cropped = Image.fromarray(np.clip(c_arr, 0, 255).astype(np.uint8))

    cropped = ImageEnhance.Contrast(cropped).enhance(1.06)
    cropped = ImageEnhance.Sharpness(cropped).enhance(1.12)

    cropped.save(DST, format="JPEG", quality=95, subsampling=0)
    PREV.parent.mkdir(parents=True, exist_ok=True)
    cropped.save(PREV, format="JPEG", quality=95, subsampling=0)
    print(f"Saved {DST} ({DST.stat().st_size} B)")


if __name__ == "__main__":
    main()
