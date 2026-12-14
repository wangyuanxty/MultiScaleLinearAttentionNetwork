"""Generate separate Wiley QREI LaTeX manuscript without altering Elsevier files."""
from __future__ import annotations

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
PAPER = ROOT / "paper"
SRC_TEX = PAPER / "Multi-Scale_Linear_Attention.tex"
DST_TEX = PAPER / "Multi-Scale_Linear_Attention_QREI.tex"

PREAMBLE_QREI = r"""% ============================================================
% Multi-Scale Linear Attention for On-Device Battery Prognostics with Prediction Intervals
%
% Target: Quality and Reliability Engineering International (Wiley, Free Format)
% ============================================================
\documentclass[9pt,twocolumn,a4paper]{extarticle}

\usepackage[T1]{fontenc}
\usepackage{newtxtext,newtxmath}
\usepackage[a4paper,left=13.5mm,right=13.5mm,top=17mm,bottom=18mm,columnsep=6mm]{geometry}
\usepackage{amsmath}
\usepackage{graphicx}
\usepackage{subcaption}
\usepackage{booktabs}
\usepackage{multirow}
\usepackage[numbers,sort&compress]{natbib}
\setlength{\bibsep}{1.2pt plus 0.4pt}
\def\bibfont{\small}
\usepackage[hidelinks]{hyperref}
\usepackage{algorithm}
\usepackage{algpseudocode}
\usepackage{xcolor}
\usepackage{titlesec}

% Crisp neutral academic section styling (no publisher branding)
\titleformat{\section}{\large\bfseries}{\thesection.}{0.5em}{}
\titleformat{\subsection}{\normalsize\bfseries}{\thesubsection}{0.5em}{}
\titleformat{\subsubsection}{\normalsize\itshape}{\thesubsubsection}{0.5em}{}
\titlespacing*{\section}{0pt}{10pt plus 2pt minus 1pt}{4pt plus 1pt}
\titlespacing*{\subsection}{0pt}{8pt plus 2pt minus 1pt}{3pt plus 1pt}
\titlespacing*{\subsubsection}{0pt}{6pt plus 1pt minus 1pt}{2pt plus 1pt}

% True column width inside a double-column float
\newlength{\colw}
\setlength{\colw}{\dimexpr(\textwidth-\columnsep)/2\relax}

\begin{document}
"""


def main() -> None:
    raw = SRC_TEX.read_text(encoding="utf-8")

    # Extract abstract and keywords cleanly from source
    abs_m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", raw, re.S)
    assert abs_m, "Abstract not found"
    abstract_body = abs_m.group(1).strip()

    kw_m = re.search(r"\\begin\{keyword\}(.*?)\\end\{keyword\}", raw, re.S)
    assert kw_m, "Keyword block not found"
    kw_body = re.sub(r"\s*\\sep\s*", "; ", kw_m.group(1).strip())

    # Extract main body starting at \section{Introduction} up to \end{document}
    intro_idx = raw.find(r"\section{Introduction}")
    assert intro_idx != -1
    body = raw[intro_idx:]

    frontmatter_qrei = (
        r"""\twocolumn[{%
\begin{@twocolumnfalse}
\begin{center}
  {\LARGE\bfseries Multi-Scale Linear Attention for On-Device Battery Prognostics with Prediction Intervals\par}
  \vspace{8pt}
  {\large Yuan Wang$^{a}$, Naiming Xie$^{a,*}$, Mingshan Li$^{b}$\par}
  \vspace{4pt}
  {\small\itshape
    $^{a}$College of Economics and Management, Nanjing University of Aeronautics and Astronautics, 29 Jiangjun Avenue, Nanjing 211106, China\\
    $^{b}$Guangdong University of Petrochemical Technology, 139 Guanduer Rd, Maoming 525011, China\par}
  \vspace{3pt}
  {\small $^{*}$Corresponding author. E-mail: \href{mailto:xienaiming@nuaa.edu.cn}{xienaiming@nuaa.edu.cn}\par}
\end{center}
\vspace{4pt}
\noindent\rule{\textwidth}{0.6pt}
\vspace{4pt}
\begin{center}
  \textbf{Abstract}
\end{center}
\vspace{2pt}
{\small\noindent """
        + abstract_body
        + r"""\par}
\vspace{5pt}
{\small\noindent\textbf{Keywords:} """
        + kw_body
        + r"""\par}
\vspace{4pt}
\noindent\rule{\textwidth}{0.6pt}
\vspace{10pt}
\end{@twocolumnfalse}
}]

"""
    )

    # 1. Remove \ifanon ... \else ... \fi blocks cleanly (always keep the non-anonymized single-blind branch)
    def keep_non_anon(text: str) -> str:
        return re.sub(
            r"\\ifanon\b.*?\\else\s*(.*?)\\fi",
            lambda m: m.group(1),
            text,
            flags=re.S,
        )

    body = keep_non_anon(body)

    # 2. Add 2 verified QREI citations cleanly in context
    old_intro_cite = "constraints life-cycle cost---the dominant expense of large-scale storage fleets\n\\cite{ref_yang_review}."
    old_intro_cite2 = "and constrains life-cycle cost---the dominant expense of large-scale storage fleets\n\\cite{ref_yang_review}."
    new_intro_cite = (
        "and constrains life-cycle cost---the dominant expense of large-scale storage fleets\n"
        "\\cite{ref_yang_review}, while active prognostic scheduling directly informs group replacement\n"
        "strategies in battery-powered systems \\cite{ref_wu_qrei2025}."
    )
    assert old_intro_cite2 in body, "Intro citation anchor not found"
    body = body.replace(old_intro_cite2, new_intro_cite, 1)

    old_rel = (
        "Multi-scale temporal fusion with state-space models has also been\n"
        "applied to battery RUL \\cite{ref_miao_meas}, and a signal-quality-aware\n"
        "predictor has been designed for noisy, resource-constrained operation\n"
        "\\cite{ref_yu_meas}."
    )
    new_rel = (
        old_rel
        + " Deep sequence networks have further been investigated for assessing\n"
        "fractional degradation dynamics and reliability bounds on lithium-ion battery\n"
        "data \\cite{ref_boros_qrei2024}."
    )
    assert old_rel in body, "Related work citation anchor not found"
    body = body.replace(old_rel, new_rel, 1)

    # 3. Complete dataset list in Data and code availability (include GOTION)
    old_data = (
        "MIT/Stanford\n"
        "(data.matr.io/1), PANASONIC and TJU (as distributed with the\n"
        "PatchFormer and RUL-Mamba repositories)."
    )
    new_data = (
        "MIT/Stanford\n"
        "(data.matr.io/1), PANASONIC, TJU, and GOTION (as distributed with the\n"
        "PatchFormer and RUL-Mamba repositories)."
    )
    assert old_data in body, "Data availability anchor not found"
    body = body.replace(old_data, new_data, 1)

    # 4. Replace Elsevier boilerplate section titles with Wiley-native headings & refs_qrei
    body = body.replace(
        r"\section*{CRediT authorship contribution statement}",
        r"\section*{Author contributions}",
    )
    body = body.replace(
        r"\section*{Declaration of competing interest}",
        r"\section*{Conflict of interest}",
    )
    # Remove Elsevier Generative AI disclosure block cleanly for QREI
    body = re.sub(
        r"\n*\\section\*\{Declaration of Generative AI and AI-assisted technologies in the writing process\}.*?(?=\\bibliographystyle)",
        "\n\n",
        body,
        flags=re.S,
    )
    body = body.replace(r"\bibliographystyle{elsarticle-num}", r"\bibliographystyle{unsrtnat}")
    body = body.replace(r"\bibliography{refs}", r"\bibliography{refs_qrei}")

    DST_TEX.write_text(PREAMBLE_QREI + frontmatter_qrei + body, encoding="utf-8")
    print(f"Wrote {DST_TEX} cleanly without modifying {SRC_TEX.name}.")


if __name__ == "__main__":
    main()
