"""Generate tailored 1-page Cover Letter for Quality and Reliability Engineering International (Wiley)."""
from __future__ import annotations

import pathlib
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "paper" / "cover_letter_QREI.docx"


def add_p(doc: Document, text: str = "", *, bold: bool = False, italic: bool = False,
          size: float = 10.0, space_after: float = 4.5, align=WD_ALIGN_PARAGRAPH.LEFT,
          color: RGBColor | None = None):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.12
    if text:
        r = p.add_run(text)
        r.bold = bold
        r.italic = italic
        r.font.name = "Calibri"
        r.font.size = Pt(size)
        if color is not None:
            r.font.color.rgb = color
    return p


def main() -> None:
    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = Inches(0.68)
    sec.bottom_margin = Inches(0.65)
    sec.left_margin = Inches(0.85)
    sec.right_margin = Inches(0.85)

    teal = RGBColor(0x0F, 0x76, 0x6E)
    slate = RGBColor(0x47, 0x55, 0x69)

    add_p(doc, "Naiming Xie", bold=True, size=11.0, space_after=1.0)
    add_p(doc, "College of Economics and Management, Nanjing University of Aeronautics and Astronautics", size=9.5, space_after=1.0, color=slate)
    add_p(doc, "29 Jiangjun Avenue, Nanjing 211106, China  |  xienaiming@nuaa.edu.cn", size=9.5, space_after=10.0, color=slate)

    add_p(doc, "Editorial Office", bold=True, size=10.0, space_after=1.0)
    add_p(doc, "Quality and Reliability Engineering International", italic=True, size=10.0, space_after=1.0, color=teal)
    add_p(doc, "13 December 2026", size=10.0, space_after=10.0)

    add_p(doc, "Dear Editor,", bold=True, size=10.0, space_after=6.0)

    add_p(
        doc,
        "We wish to submit our manuscript entitled \"Multi-Scale Linear Attention for On-Device Battery "
        "Prognostics with Prediction Intervals\" for consideration as an original research article in "
        "Quality and Reliability Engineering International.",
        size=10.0, space_after=6.0,
    )

    add_p(
        doc,
        "In industrial prognostics and health management (PHM), remaining useful life (RUL) models for "
        "lithium-ion battery fleets must satisfy four reliability requirements simultaneously: accurate trajectory "
        "tracking across non-monotonic capacity regeneration, calibrated prediction uncertainty for risk-aware "
        "replacement scheduling, stability over long-horizon extrapolation through the end-of-life (EOL) tail, and "
        "deterministic execution within microcontroller memory budgets. Existing cloud-oriented sequence models "
        "rarely fulfill these reliability and edge-deployment criteria together.",
        size=10.0, space_after=6.0,
    )

    add_p(
        doc,
        "Our manuscript makes the following key contributions aligned with the journal's scope:",
        size=10.0, space_after=4.0,
    )

    bullets = [
        ("Fixed-state linear-attention backbone & MCU verification: ",
         "Built on Gated DeltaNet-2, the encoder maintains a constant-size recurrent state (8 KB per layer) "
         "regardless of context length and is verified in freestanding C99 on an STM32F407ZGT6 microcontroller "
         "(90 KB static SRAM, 504 KB INT8 weights, 0.103 s per inference, and 12 ULPs agreement with host C)."),
        ("Multi-scale exchange & interpretable stage awareness: ",
         "Three parallel patch branches (2/4/8) exchange coarse stage-query context at every layer, lowering "
         "regeneration-segment MAE while unsupervisedly encoding early/mid/late life stages (93.2% linear separability)."),
        ("Single-pass calibrated prediction intervals: ",
         "A pinball-trained quantile head paired with split conformalized quantile regression (CQR) outputs calibrated "
         "95% intervals (93.5% ± 0.9% empirical coverage across 10 seeds) in one forward pass, directly supporting "
         "conservative P2.5 EOL replacement policies without ensembling."),
        ("Long-horizon degradation-state rollout: ",
         "An explicit, irreversible internal capacity-loss state trained on multi-step targets suppresses self-fed "
         "rollout drift, lowering full-horizon rollout MAE by 1.2×–7.7× across all six public benchmarks spanning "
         "four chemistries (LCO, NCA, NCM, LFP; up to 27 Ah cells), while ranking #1 on four and top-2 on all six "
         "datasets in one-step MAE."),
    ]
    for lead, body in bullets:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(3.2)
        p.paragraph_format.line_spacing = 1.10
        r1 = p.add_run(lead)
        r1.bold = True
        r1.font.name = "Calibri"
        r1.font.size = Pt(9.5)
        r2 = p.add_run(body)
        r2.font.name = "Calibri"
        r2.font.size = Pt(9.5)

    add_p(
        doc,
        "We confirm that this manuscript is original, has not been published previously, and is not under "
        "consideration for publication elsewhere. All authors have approved the manuscript and declare no conflicts "
        "of interest. Thank you for your time and consideration.",
        size=10.0, space_after=10.0,
    )

    add_p(doc, "Sincerely,", size=10.0, space_after=4.0)
    add_p(doc, "Naiming Xie (Corresponding Author)", bold=True, size=10.0, space_after=1.0)
    add_p(doc, "On behalf of all authors: Yuan Wang, Naiming Xie, Mingshan Li", size=9.5, space_after=0.0, color=slate)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT)
    print(f"Saved {OUT} ({OUT.stat().st_size} B)")


if __name__ == "__main__":
    main()
