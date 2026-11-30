"""Upright, downsized copies of the STM32F407ZGT6 board photos for the paper.

The camera writes landscape rasters with an EXIF orientation tag, which
pdflatex ignores, so the images would be included on their side.  This
applies the EXIF rotation and caps the long edge at 1600 px to keep the
PDF small.  Originals are left untouched.
"""
from __future__ import annotations

import os

from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.join(os.path.dirname(HERE), "paper")
PAIRS = (("cortexm4_2.jpg", "cortexm4_front.jpg", (180, -90)),
         ("cortexm4_1.jpg", "cortexm4_back.jpg", (90,)))
LONG_EDGE = 1600


def main() -> None:
    for src_name, dst_name, rots in PAIRS:
        src = os.path.join(PAPER, src_name)
        dst = os.path.join(PAPER, dst_name)
        im = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
        # The back was photographed with the board turned top-to-bottom;
        # the 180 restores a common edge-up with the front.  The final
        # clockwise turn lays both boards horizontally.
        for deg in rots:
            im = im.rotate(deg, expand=True)
        scale = LONG_EDGE / max(im.size)
        if scale < 1:
            im = im.resize((round(im.width * scale), round(im.height * scale)),
                           Image.LANCZOS)
        im.save(dst, quality=88, optimize=True)
        print(f"{dst_name}: {im.size[0]}x{im.size[1]} "
              f"{os.path.getsize(dst) / 1024:.0f} KB")


if __name__ == "__main__":
    main()