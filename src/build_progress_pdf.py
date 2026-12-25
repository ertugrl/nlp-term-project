"""Generate beginner-friendly + professor/agent-handoff Turkish progress & comparison PDF.

Builds 4 high-resolution (300 DPI) matplotlib charts and compiles an A4 XeLaTeX
report with Tectonic to:
    D:\\SemEval\\SEMEVAL_ILERLEME_VE_KIYAS_RAPORU.pdf

Uses ONLY verified final numbers from disk:
  - report/tables/main.tex (Interim baseline)
  - results/v2_summary.json (v2)
  - results/v3_summary.json (v3, 10 families / 50 checkpoints)
  - results/v4_clean_summary.json (v4 clean non-distilled, zero teacher echo)
  - results/v4_distill_only_summary.json (v4 standalone 4-encoder distill_only)
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = Path(r"D:\SemEval\repo")
OUT_DIR = ROOT / "report" / "progress_report"
FIG_DIR = OUT_DIR / "figs"
BUILD_DIR = OUT_DIR / "build"
FINAL_PDF = Path(r"D:\SemEval\SEMEVAL_ILERLEME_VE_KIYAS_RAPORU.pdf")
TECTONIC = Path(r"D:\SemEval\tools\tectonic\tectonic.exe")

# Palette
NAVY = "#0F2942"
SLATE = "#64748B"
LIGHT_GRAY = "#E2E8F0"
BLUE = "#2563EB"
TEAL = "#0D9488"
EMERALD = "#059669"
AMBER = "#D97706"
CORAL = "#DC2626"
PURPLE = "#6D28D9"
GRAY_BAR = "#94A3B8"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})


def make_fig1_progression() -> Path:
    """4-Track Average progression across F1, SoftCons, HardCons (v1 -> v2 -> v3 -> v4)."""
    labels = [
        "İlk Rapor\n(indep)",
        "İlk Rapor\n(yasak jnt*)",
        "v2\n(17 ckpt, ss)",
        "v3\n(50 ckpt, ind)",
        "v3\n(50 ckpt, ss)",
        "v4 Distill\n(4 enc, ind)",
        "v4 Ana\n(two_stg, ss)",
        "v4 Eşlikçi\n(meta_sym, ss)",
    ]
    f1   = [78.72, 78.86, 80.26, 82.08, 82.91, 82.14, 84.65, 85.17]
    soft = [85.95, 90.27, 90.87, 91.95, 96.00, 92.13, 95.65, 96.87]
    hard = [80.25, 82.78, 83.39, 86.33, 89.11, 86.31, 90.31, 91.59]
    colors = [GRAY_BAR, "#CBD5E1", "#60A5FA", "#2DD4BF", TEAL, PURPLE, "#10B981", "#047857"]

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.5), constrained_layout=True)
    panels = [
        (axes[0], "Ağırlıklı F1 (%)\n[Doğru sınıflandırma]", f1, (76, 88.2), "+5.93", "+6.45"),
        (axes[1], "SoftCons (%)\n[Yön tutarlılığı]", soft, (83, 100.5), "+9.70", "+10.92"),
        (axes[2], "HardCons (%)\n[İki yön de doğru]", hard, (77, 95.0), "+10.06", "+11.34"),
    ]
    x = np.arange(len(labels))
    for ax, title, vals, ylim, d_ind, d_jnt in panels:
        bars = ax.bar(x, vals, color=colors, width=0.72, edgecolor="white", linewidth=0.8, zorder=3)
        ax.set_title(title, fontsize=11, fontweight="bold", color=NAVY, pad=10)
        ax.set_ylim(*ylim)
        ax.grid(axis="y", color=LIGHT_GRAY, linestyle="--", linewidth=0.7, zorder=0)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.0, rotation=28, ha="right", color="#334155")
        ax.tick_params(axis="y", labelsize=8.5, colors="#475569")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for i, (b, v) in enumerate(zip(bars, vals)):
            fw = "bold" if i >= 5 else "normal"
            ax.text(b.get_x() + b.get_width() / 2, v + (ylim[1] - ylim[0]) * 0.015,
                    f"{v:.2f}", ha="center", va="bottom", fontsize=6.5, fontweight=fw, color=NAVY)
        ax.text(
            0.03, 0.96,
            f"two_stg vs ilk ind: {d_ind}\nmeta_sym vs ilk ind: {d_jnt}",
            transform=ax.transAxes, ha="left", va="top", fontsize=6.8, fontweight="bold",
            color=NAVY,
            bbox=dict(boxstyle="round,pad=0.32", facecolor="#ECFDF5", edgecolor=EMERALD, linewidth=0.9),
        )

    fig.suptitle(
        "4 Kulvar Ortalaması Gelişimi: İlk Rapor (8856901.pdf) → v2 → v3 → v4 Final (Temiz Meta-Stack + Öz-Damıtma)",
        fontsize=12.4, fontweight="bold", color=NAVY, y=1.08,
    )
    out = FIG_DIR / "fig1_progression.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig2_per_track() -> Path:
    """2x2 per-track comparison: İlk indep vs v3 ss vs primary v4 two_stage_sym (ind & ss)."""
    tracks = {
        "Track 1 — İngilizce (EN)": {
            "ilk_i": [83.66, 89.89, 86.64],
            "v3_s":  [86.81, 96.03, 92.78],
            "v4_i":  [86.81, 91.70, 89.17],
            "v4_s":  [86.99, 94.95, 92.42],
            "rank":  "Hard #4 | F1 #14*",
        },
        "Track 2 — İspanyolca (ES)": {
            "ilk_i": [78.78, 87.36, 80.51],
            "v3_s":  [83.76, 96.39, 89.89],
            "v4_i":  [84.61, 92.78, 88.09],
            "v4_s":  [84.51, 96.39, 90.61],
            "rank":  "Hard #7 | F1 #17*",
        },
        "Track 3 — Baskça (EU)": {
            "ilk_i": [76.42, 82.67, 77.26],
            "v3_s":  [80.20, 95.31, 85.56],
            "v4_i":  [83.64, 90.61, 85.56],
            "v4_s":  [84.34, 94.58, 89.17],
            "rank":  "Hard #4 | F1 #9*",
        },
        "Track 4 — Karma (6 Dil Çifti)": {
            "ilk_i": [76.02, 83.87, 76.59],
            "v3_s":  [80.86, 96.27, 88.21],
            "v4_i":  [82.66, 92.00, 86.58],
            "v4_s":  [82.75, 96.69, 89.05],
            "rank":  "Hard #5 | F1 #14*",
        },
    }
    metrics = ["Ağırlıklı F1", "SoftCons", "HardCons"]
    x = np.arange(3)
    w = 0.19

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 7.6), constrained_layout=True)
    series = [
        ("ilk_i", "İlk Rapor (indep)", GRAY_BAR),
        ("v3_s",  "v3 10-Aile meta_sym (self-swap)", "#60A5FA"),
        ("v4_i",  "v4 Ana two_stage_sym (indep)", TEAL),
        ("v4_s",  "v4 Ana two_stage_sym (self-swap)", EMERALD),
    ]
    for ax, (tname, data) in zip(axes.flat, tracks.items()):
        for idx, (k, lbl, col) in enumerate(series):
            vals = data[k]
            bars = ax.bar(x + (idx - 1.5) * w, vals, width=w, label=lbl, color=col, edgecolor="white", linewidth=0.6, zorder=3)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.1f}",
                        ha="center", va="bottom", fontsize=6.5, fontweight="bold" if idx >= 2 else "normal", color=NAVY)
        df1 = data["v4_s"][0] - data["ilk_i"][0]
        dhc = data["v4_s"][2] - data["ilk_i"][2]
        ax.set_title(tname, fontsize=11, fontweight="bold", color=NAVY, pad=8)
        ax.text(
            0.02, 0.96,
            f"v4 (ss) vs İlk (ind): F1 {df1:+.2f} | Hard {dhc:+.2f}   [{data['rank']}]",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.2, fontweight="bold", color=NAVY,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#F0FDFA", edgecolor=TEAL, linewidth=0.8),
        )
        ax.set_xticks(x)
        ax.set_xticklabels(metrics, fontsize=9.2, fontweight="bold", color="#334155")
        ax.set_ylim(72, 104.5)
        ax.grid(axis="y", color=LIGHT_GRAY, linestyle="--", linewidth=0.7, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="y", labelsize=8.5, colors="#475569")

    handles, lbls = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, lbls, loc="upper center", bbox_to_anchor=(0.5, 1.05), ncol=4, frameon=False, fontsize=9.1)
    fig.suptitle(
        "Kulvar Bazında Karşılaştırma — Ana Sistem two_stage_sym (*varsayımsal sıra /48, gönderilmedi, dev %)",
        fontsize=12.1, fontweight="bold", color=NAVY, y=1.10,
    )
    out = FIG_DIR / "fig2_per_track.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig3_v4_breakthroughs() -> Path:
    """Two-panel key v4 engineering breakthroughs:
    Left: Single-model & MT v3 gains vs v3 entire 50-ckpt ensemble (ALL-4 F1 & EU F1).
    Right: Teacher echo diagnosis vs clean split + standalone 4-encoder distillation.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.7), constrained_layout=True)

    # Panel A: Single-model breakthroughs & MT v3 jump
    cats_a = [
        "DeBERTa-L\n(MT v1, 1.3B)",
        "DeBERTa-L\n(MT v3, LLM)",
        "RoBERTa-eus\n(EU uzman)",
        "Latxa-8B-eu\n(EU uzman)",
        "Qwen2.5-14B\n(native)",
        "v3 Ensemble\n(50 ckpt)",
        "Latxa-8B-multi\n(TEK MODEL)",
    ]
    vals_a = [77.7, 79.2, 73.2, 81.5, 81.5, 82.08, 83.8]
    cols_a = ["#93C5FD", BLUE, "#FCD34D", AMBER, "#A78BFA", SLATE, EMERALD]
    xa = np.arange(len(cats_a))
    ba = axes[0].bar(xa, vals_a, width=0.68, color=cols_a, edgecolor="white", linewidth=0.8, zorder=3)
    axes[0].axhline(82.08, color=CORAL, linestyle="--", linewidth=1.1, zorder=2, label="v3 50-ckpt indep (82.08)")
    for bi, vi in zip(ba, vals_a):
        axes[0].text(bi.get_x() + bi.get_width()/2, vi + 0.35, f"{vi:.1f}",
                     ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=NAVY,
                     bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.85), zorder=5)
    axes[0].set_title("A) Tek Model Atılımları ve MT v3 Etkisi (indep F1, %)", fontsize=10.6, fontweight="bold", color=NAVY, pad=9)
    axes[0].set_xticks(xa)
    axes[0].set_xticklabels(cats_a, fontsize=7.0, rotation=22, ha="right", color="#334155")
    axes[0].set_ylim(68, 87.2)
    axes[0].grid(axis="y", color=LIGHT_GRAY, linestyle="--", linewidth=0.7, zorder=0)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    axes[0].legend(frameon=True, facecolor="white", edgecolor=LIGHT_GRAY, fontsize=7.6, loc="upper left")

    # Panel B: Teacher Echo observation (same system: meta_sym) + Standalone Distill (meta_sym OOF winner) vs v3
    cats_b = [
        "meta_sym\n(Temiz, OOF)",
        "meta_sym\n(Temiz, DEV ss)",
        "Karışık\n(+Yankı, OOF)",
        "Karışık\n(+Yankı, DEV ss)",
        "v3 50-ckpt\n(indep)",
        "4-Enc Distill\n(meta_sym, ind)",
    ]
    vals_b = [86.33, 85.08, 86.98, 84.58, 82.08, 82.14]
    cols_b = ["#5EEAD4", TEAL, "#FCA5A5", CORAL, GRAY_BAR, PURPLE]
    xb = np.arange(len(cats_b))
    bb = axes[1].bar(xb, vals_b, width=0.66, color=cols_b, edgecolor="white", linewidth=0.8, zorder=3)
    for bi, vi in zip(bb, vals_b):
        axes[1].text(bi.get_x() + bi.get_width()/2, vi + 0.16, f"{vi:.2f}",
                     ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=NAVY)
    axes[1].annotate("OOF şişti\n(+0.65)", xy=(2, 87.38), xytext=(2.0, 88.25),
                     ha="center", fontsize=6.6, color=CORAL, fontweight="bold")
    axes[1].annotate("DEV F1\n(−0.50*)", xy=(3, 85.0), xytext=(3.05, 85.95),
                     ha="center", fontsize=6.6, color=CORAL, fontweight="bold")
    axes[1].annotate("v3 ile\neşdeğer", xy=(5, 82.55), xytext=(5.0, 83.60),
                     ha="center", fontsize=6.8, color=PURPLE, fontweight="bold")
    axes[1].set_title("B) Öğretmen Yankısı (Aynı Sistem: meta_sym) & Öz-Damıtma (%)", fontsize=10.3, fontweight="bold", color=NAVY, pad=9)
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels(cats_b, fontsize=7.1, rotation=22, ha="right", color="#334155")
    axes[1].set_ylim(80.5, 89.4)
    axes[1].grid(axis="y", color=LIGHT_GRAY, linestyle="--", linewidth=0.7, zorder=0)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    fig.suptitle(
        "v4'ün İki Büyük Bilimsel Dersi: LLM/MT v3 Sıçraması ve Öğretmen Yankısı (dev & OOF, %)",
        fontsize=12.6, fontweight="bold", color=NAVY, y=1.08,
    )
    out = FIG_DIR / "fig3_v4_breakthroughs.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig4_pipeline_arch() -> Path:
    """Clean 4-stage evolution diagram: İlk Rapor -> v2 -> v3 -> v4 Final."""
    fig, ax = plt.subplots(figsize=(14.4, 5.2))
    ax.set_xlim(0, 128)
    ax.set_ylim(0, 50)
    ax.axis("off")

    def draw_card(x, y, w, h, title, title_bg, body_lines, border_col, footer_lines):
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.45,rounding_size=1.2",
                             facecolor="#F8FAFC", edgecolor=border_col, linewidth=1.5, zorder=2)
        ax.add_patch(box)
        hdr = FancyBboxPatch((x, y + h - 6.0), w, 6.0, boxstyle="round,pad=0.45,rounding_size=1.0",
                             facecolor=title_bg, edgecolor=title_bg, linewidth=0.8, zorder=3)
        ax.add_patch(hdr)
        ax.text(x + w / 2, y + h - 3.0, title, ha="center", va="center",
                color="white", fontsize=9.2, fontweight="bold", zorder=4)
        cur_y = y + h - 9.0
        for line in body_lines:
            ax.text(x + 1.1, cur_y, line, ha="left", va="top", color="#1E293B", fontsize=7.2, zorder=4)
            cur_y -= 3.55
        pill = FancyBboxPatch((x + 0.9, y + 1.2), w - 1.8, 6.7,
                              boxstyle="round,pad=0.22,rounding_size=0.8",
                              facecolor=title_bg, alpha=0.11, edgecolor=border_col, linewidth=0.9, zorder=3)
        ax.add_patch(pill)
        ax.text(x + w / 2, y + 5.7, footer_lines[0], ha="center", va="center",
                color=NAVY, fontsize=7.0, fontweight="bold", zorder=4)
        ax.text(x + w / 2, y + 2.9, footer_lines[1], ha="center", va="center",
                color=NAVY, fontsize=7.0, fontweight="bold", zorder=4)

    draw_card(
        1.2, 4.2, 26.8, 39.2,
        "1. İLK RAPOR (v1)", SLATE,
        [
            "• Tek aile: mDeBERTa / XLM-R",
            "• MD5 dilim (%19.5 NEG)",
            "• Ayarsız tutarlılık (λ=1.0)",
            "• Ağırlıklar kaydedilmedi",
            "• ZIP gönderim hattı yok",
            "• Yasak: joint eşleştirme*",
        ],
        SLATE,
        ("ind: 78.72 / 85.95 / 80.25", "jnt*: 78.86 / 90.27 / 82.78"),
    )
    draw_card(
        34.1, 4.2, 26.8, 39.2,
        "2. v2 (58 Koşu)", BLUE,
        [
            "• Kural 1 rejimi ayrıldı",
            "• Tabakalı pair_id bölme",
            "• fp32 ana + bf16 autocast",
            "• 6 kodlayıcı + JS kaybı",
            "• Resmi ZIP hattı yazıldı",
            "• Qwen başlığı henüz kırık",
        ],
        BLUE,
        ("ind: 79.92 / 87.89 / 81.47", "ss:  80.26 / 90.87 / 83.39"),
    )
    draw_card(
        67.0, 4.2, 26.8, 39.2,
        "3. v3 (50/50 Model)", TEAL,
        [
            "• 5-Kat CV (%100 train OOF)",
            "• NLLB-1.3B EN-Pivot (7.045)",
            "• Düzeltilmiş Qwen-3B LoRA",
            "• 10 aile (Enc + Cross + LLM)",
            "• Simetrik OOF Meta-Stack",
            "• Sıfır dev sızıntısı",
        ],
        TEAL,
        ("ind: 82.08 / 91.95 / 86.33", "ss:  82.91 / 96.00 / 89.11"),
    )
    draw_card(
        99.9, 4.2, 26.8, 39.2,
        "4. v4 FINAL (Colab+Yerel)", EMERALD,
        [
            "• Colab A100: Latxa-8B bf16,",
            "  Qwen2.5-14B QLoRA, MT v3",
            "• MT v3 LLM parça çevirisi",
            "• Gruplu + budanmış yığma",
            "• Öğretmen yankısı ayrıldı",
            "• 4-Enc Öz-Damıtma (indep)",
        ],
        EMERALD,
        ("ana: 84.43 / 91.77 / 87.35", "ss:  84.65 / 95.65 / 90.31"),
    )

    for x0, x1, txt, col in [
        (28.5, 33.6, "+1.2 F1\n+1.2 H", BLUE),
        (61.4, 66.5, "+2.2 F1\n+4.9 H", TEAL),
        (94.3, 99.4, "+2.2 F1\n+2.5 H", EMERALD),
    ]:
        ax.annotate("", xy=(x1, 23.5), xytext=(x0, 23.5),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.45,head_length=0.65", color=col, lw=2.2))
        ax.text((x0 + x1) / 2, 25.4, txt, ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=col)

    ax.text(64.0, 46.8, "DiCo-NLI (SemEval-2027 Task 2) Mimari Evrimi — Yerel RTX 5060 (8 GB) + Colab A100-40GB",
            ha="center", va="center", fontsize=12.6, fontweight="bold", color=NAVY)
    ax.text(64.0, 1.4, "*joint = yasak dosya eşleştirmesi (yalnız analitik kıyas).   Ana: two_stage_sym (#13/#6/#5 of 48)   |   Eşlikçi: meta_sym (ss 85.17/96.87/91.59; #11/#2/#3).",
            ha="center", va="center", fontsize=7.2, color=SLATE, style="italic")

    out = FIG_DIR / "fig4_pipeline_arch.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


TEX_CONTENT = r"""\documentclass[10pt,a4paper]{article}

\usepackage[top=0.75cm,bottom=0.75cm,left=1.25cm,right=1.25cm,includehead,includefoot,headheight=13pt,headsep=7pt,footskip=13pt]{geometry}
\usepackage{fontspec}
\setmainfont{texgyretermes}[Extension=.otf, UprightFont=*-regular, BoldFont=*-bold,
  ItalicFont=*-italic, BoldItalicFont=*-bolditalic]
\setsansfont{texgyreheros}[Extension=.otf, UprightFont=*-regular, BoldFont=*-bold,
  ItalicFont=*-italic, BoldItalicFont=*-bolditalic]
\setmonofont{Inconsolatazi4}[Extension=.otf, UprightFont=*-Regular, BoldFont=*-Bold, Scale=MatchLowercase]
\usepackage[shorthands=off,turkish]{babel}
\usepackage{xcolor}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{tabularx}
\usepackage{array}
\usepackage{amsmath}
\usepackage{amssymb}
\usepackage{enumitem}
\usepackage{fancyhdr}
\usepackage{hyperref}

\definecolor{navy}{HTML}{0F2942}
\definecolor{teal}{HTML}{0D9488}
\definecolor{emerald}{HTML}{059669}
\definecolor{blueacc}{HTML}{2563EB}
\definecolor{amber}{HTML}{D97706}
\definecolor{coral}{HTML}{DC2626}
\definecolor{purpleacc}{HTML}{6D28D9}
\definecolor{slate}{HTML}{475569}
\definecolor{softbg}{HTML}{F1F5F9}
\definecolor{mintbg}{HTML}{ECFDF5}
\definecolor{bluebg}{HTML}{EFF6FF}
\definecolor{purplebg}{HTML}{F5F3FF}

\hypersetup{
  colorlinks=true,
  linkcolor=navy,
  urlcolor=blueacc,
  pdftitle={DiCo-NLI (SemEval-2027 Task 2) Final v4 İlerleme ve Kıyaslama Raporu},
  pdfauthor={ITU DiCo-NLI Çalışma Grubu}
}

\pagestyle{fancy}
\fancyhf{}
\renewcommand{\headrulewidth}{0.4pt}
\fancyhead[L]{\sffamily\footnotesize\color{slate}DiCo-NLI (SemEval-2027 Task 2) — Final v4 İlerleme, Kıyaslama ve Sunum Rehberi}
\fancyhead[R]{\sffamily\footnotesize\color{slate}25 Aralık 2026 \textbullet\ Final: 55/55 v4 + 50/50 v3 Koşu}
\fancyfoot[L]{\sffamily\footnotesize\color{slate}Depo: \texttt{D:\textbackslash SemEval\textbackslash repo} \textbullet\ Yedek: \texttt{SemEval\_FINAL\_v4\_Yedek\_20261225.zip}}
\fancyfoot[R]{\sffamily\footnotesize\color{slate}Sayfa \thepage}

\setlength{\parindent}{0pt}
\setlength{\parskip}{2.0pt}

\newcommand{\kpicardsub}[4]{%
  \fcolorbox{#1}{white}{%
    \parbox[t][1.55cm][c]{0.23\textwidth}{%
      \centering
      {\sffamily\scriptsize\bfseries\color{slate}#2}\\[2pt]
      {\sffamily\large\bfseries\color{#1}#3}\\[2pt]
      {\sffamily\scriptsize\color{slate}#4}
    }%
  }%
}
\newcommand{\callout}[3]{%
  \vspace{2pt}
  \noindent\fcolorbox{#1}{#2}{%
    \parbox{\dimexpr\textwidth-2\fboxsep-2\fboxrule\relax}{\vspace{2.5pt}#3\vspace{2.5pt}}%
  }\vspace{2.5pt}
}
\newcommand{\secbar}[2]{%
  \vspace{5pt}
  \noindent{\color{navy}\rule{\textwidth}{1.2pt}}\\[1.5pt]
  {\sffamily\large\bfseries\color{navy}#1\quad}{\sffamily\normalsize\color{slate}#2}\\[2pt]
}

\begin{document}

% ==================== BANNER HEADER ====================
\noindent\colorbox{navy}{%
  \parbox{\dimexpr\textwidth-2\fboxsep\relax}{%
    \vspace{9pt}\hspace{8pt}%
    \parbox{\dimexpr\textwidth-2\fboxsep-16pt\relax}{%
      {\sffamily\scriptsize\bfseries\color{cyan!40!white}SEMEVAL-2027 TASK 2 (DiCo-NLI) \textbullet\ FİNAL v4 KARŞILAŞTIRMA, SUNUM VE AJAN DEVİR RAPORU}\\[4pt]
      {\sffamily\LARGE\bfseries\color{white}İlk Rapordan (\texttt{8856901.pdf}) Final v4 Sistemine:\\Nasıl İyileştirdik ve Nereye Geldik?}\\[5pt]
      {\sffamily\small\color{white!85!black}Projeyi hiç bilmeyen birinin bile okuyabileceği sade anlatım, hocaya sunum için kanıtlı özet ve başka yapay zeka ajanlarına doğrudan verilebilecek tam teknik devir belgesidir.}\\[5pt]
      {\sffamily\scriptsize\color{white!75!black}\textbf{Tarih:} 25 Aralık 2026 \quad|\quad \textbf{Donanım:} Yerel RTX 5060 (8\,GB) + Google Colab A100-SXM4-40GB \quad|\quad \textbf{Durum:} Final v4 Tamamlandı (0 Hata)}
    }%
    \vspace{9pt}
  }%
}

\vspace{7pt}

% ==================== KPI CARDS ====================
\noindent
\kpicardsub{emerald}{ANA v4 ARTIŞI (ss)}{\textbf{+5.93 / +10.06}}{F1 84.65 \textbullet\ Hard 90.31 (ind: 84.43/87.35)}\hfill
\kpicardsub{teal}{EŞLİKÇİ meta\_sym (ss)}{\textbf{85.17 / 91.59}}{train ss OOF \#1 (87.73) \textbullet\ Soft 96.87}\hfill
\kpicardsub{blueacc}{CODABENCH (48 TEMİZ)}{\textbf{\#13/\#6/\#5}}{two\_stg (meta: \#11/\#2/\#3*)}\hfill
\kpicardsub{purpleacc}{ÖZ-DAMITMA (META\_SYM)}{\textbf{82.14 / 86.31}}{4 kodlayıcı $\approx$ 50-ckpt v3!}

\vspace{4pt}

\callout{emerald}{mintbg}{%
  \sffamily\footnotesize\textbf{\color{navy}Tek Paragrafta Final Özet:} İlk ara rapor (\texttt{8856901.pdf}) yalnız küçük kodlayıcılar ve yarışma kurallarına aykırı \emph{joint decoding} içeriyordu (\texttt{78.72 / 85.95 / 80.25} indep). \textbf{v2} ile tüm kurallara uyum sağladık; \textbf{v3} ile 5-kat OOF, NLLB-1.3B çeviri köprüsü ve düzeltilmiş \texttt{Qwen2.5-3B} ekleyip \texttt{82.91 / 96.00 / 89.11} (\emph{ss}) aldık. Final \textbf{v4} aşamasında Google Colab A100'de \textbf{\texttt{Latxa-8B}}, \textbf{\texttt{Qwen2.5-14B}} ve LLM tabanlı birebir parça çevirisi (\textbf{MT~v3}) eğittik; damıtılmış öğrencileri öğretmen OOF hedeflerinden ayırıp otomatik OOF budamalı (\texttt{EN 14/14, ES 7/15, EU 9/16, MIX 11/13}) simetrik meta-stacking kurduk. Önceden belirlenen \emph{train indep OOF} kuralıyla seçilen \textbf{ana sistemimiz \texttt{v4\_oof\_two\_stage\_sym}} (\texttt{OOF 86.38}), \textbf{\texttt{84.43 / 91.77 / 87.35} (\emph{indep})} ve \textbf{\texttt{84.65 / 95.65 / 90.31} (\emph{ss})} alır (48 temiz CodaBench kaydı içinde varsayımsal \textbf{\#13 F1 / \#6 Soft / \#5 Hard}, gönderilmedi). Eşlik eden \texttt{v4\_oof\_meta\_sym} ise \emph{train ss OOF}'ta birinci olup (\texttt{87.73}) \textbf{\texttt{85.17 / 96.87 / 91.59}} (varsayımsal \textbf{\#11 / \#2 / \#3}; tek \%100 aykırı hariç \#1 Soft) üretir. Ayrıca 4 damıtılmış kodlayıcı LLM sınıflandırıcı olmadan tek geçişte (\emph{indep}) \textbf{\texttt{82.14 / 92.13 / 86.31}} ile 50 modelli \texttt{v3}'e eşdeğerdir (yeni ES/EU ifadeler için MT~v3 LLM çevirmeni yine gerekir).
}

% ==================== SECTION 1 ====================
\secbar{1.}{Problem Tanımı (Hiç Bilmeyen Biri İçin)}

Bilgisayara \textbf{sıralı iki kısa ifade} veriyoruz: $(a, b)$. Sistem, aradaki \textbf{yönlü anlam ilişkisini} dört etiketten birine ayırır:

\begin{center}
\small
\begin{tabularx}{\textwidth}{@{}>{\bfseries}l l X@{}}
\toprule
Etiket & Anlamı & Günlük Hayat Örneği \\
\midrule
\textsc{Eq} (Eşdeğerlik) & İki ifade aynı şeyi söyler & ``Köpek havladı'' $\leftrightarrow$ ``Bir köpek havlama sesi çıkardı'' \\
\textsc{Fwd} (İleri Kapsama) & $a$ daha özeldir, $b$'yi gerektirir & ``\textbf{Beyaz köpek}'' $\to$ ``\textbf{Köpek}'' \\
\textsc{Bwd} (Geri Kapsama) & $b$ daha özeldir, $a$'yı gerektirir & ``\textbf{Köpek}'' $\leftarrow$ ``\textbf{Beyaz köpek}'' (Sıra değişince yön döner!) \\
\textsc{NegOth} (Diğer) & İlgisiz, zıt veya zayıf ilişki & ``Beyaz köpek'' / ``Kırmızı araba'' \\
\bottomrule
\end{tabularx}
\end{center}

\begin{itemize}[leftmargin=1.2em,itemsep=1.8pt,topsep=1pt]
  \item \textbf{4 Kulvar:} \textbf{EN} (3.042 eğitim / 660 dev), \textbf{ES} (3.042 / 660), \textbf{EU — Baskça} (3.042 / 660) ve \textbf{Karma — 6 dil çifti} (18.252 / 3.960).
  \item \textbf{3 Resmi Metrik (\%, yüksek = iyi):} \textbf{Weighted F1} (4 sınıf genel doğruluk), \textbf{SoftCons} (altın etikete bakmadan modelin kendisiyle çelişmemesi — \emph{O1 uyarısı: hep \textsc{Eq} diyen kör bir model bile \%100 alır!}) ve \textbf{HardCons} (hem $(a,b)$ hem tersi $(b,a)$ aynı anda \emph{doğru} — en zor ve en anlamlı ölçüt).
  \item \textbf{CodaBench Kural~1 (Kritik!):} Her tahmin yalnız o satırın iki ifadesine bakabilir. Ters satırı test dosyasında arayıp eşleştirmek (\emph{joint}) \textbf{yasaktır}. Biz gönderim hattında yalnız \textbf{\emph{indep}} (\%100 güvenli tek geçiş) ve \textbf{\emph{self-swap}} (dosyaya bakmadan kendi $(a,b)$ ve $(b,a)$ çiftini puanlama; Issue~\#3 yanıtı beklemede) modlarını kullanıyoruz.
\end{itemize}

% ==================== SECTION 2 ====================
\secbar{2.}{v1 $\to$ v2 $\to$ v3 $\to$ v4 Mimari Evrimi}

\begin{center}
\vspace{-4pt}
\includegraphics[width=0.90\textwidth,height=4.3cm,keepaspectratio]{figs/fig4_pipeline_arch.png}
\vspace{-5pt}
\end{center}

\begin{center}
\scriptsize\renewcommand{\arraystretch}{0.95}
\begin{tabularx}{\textwidth}{@{}>{\bfseries}p{2.7cm} X X@{}}
\toprule
Aşama & Temel Sorun / Fırsat & Getirdiğimiz Mühendislik Çözümü \\
\midrule
v2 (Temel Düzeltme) & Yasak \emph{joint}, kaydedilmemiş ağırlıklar, MD5 dilim sapması, \texttt{bf16} AdamW donması & Kural~1 rejimi ayrıldı; tabakalı \texttt{pair\_id} bölümü, \texttt{fp32+bf16 autocast}, JS tutarlılık kaybı ve resmi ZIP hattı kuruldu. \\
v3 (Çeşitlilik + LLM) & Tek tip kodlayıcı tavanı; \texttt{Qwen-3B}'de rastgele başlık ve sıfır gradyan hatası & 5-kat OOF CV, \texttt{NLLB-1.3B} EN-pivot (7.045 ifade), $\{A,B,C,D\}$ sonraki-token kafalı \texttt{Qwen-3B}, 10 aile + simetrik meta-stack. \\
v4 (Colab A100 + Bilim) & 8\,GB VRAM sınırı, Baskça darboğazı, NLLB fazla nokta/halüsinasyonu, Issue~\#3 riski & Colab A100'de \texttt{Latxa-8B} (\texttt{bf16}), \texttt{Qwen2.5-14B} (4-bit), \textbf{MT~v3 LLM parça çevirisi}, gruplu+budanmış \texttt{meta\_sym} ve \textbf{4-kodlayıcı öz-damıtma}. \\
\bottomrule
\end{tabularx}
\end{center}

\newpage

% ==================== SECTION 3 ====================
\secbar{3.}{Doğrulanmış İlerleme Tabloları ve Grafikler (\texttt{dev}, \%)}

\begin{center}
\vspace{-4pt}
\includegraphics[width=0.94\textwidth,height=5.8cm,keepaspectratio]{figs/fig1_progression.png}
\vspace{-5pt}
\end{center}

\subsection*{3.1 Ana Karşılaştırma Tablosu (4-Kulvar Ortalaması, sıfır \texttt{dev} sızıntısı)}
\vspace{-5pt}
\begin{center}
\scriptsize\renewcommand{\arraystretch}{0.98}
\begin{tabularx}{\textwidth}{@{}X c c c l@{}}
\toprule
\textbf{Sistem / Aşama} & \textbf{\emph{indep} (F1 / Soft / Hard)} & \textbf{\emph{self-swap} (F1 / Soft / Hard)} & \textbf{OOF Seçim} & \textbf{vs İlk \emph{indep} (ss)} \\
\midrule
İlk Rapor (\texttt{mDeBERTa-NLI} 3s) & 78.72 / 85.95 / 80.25 & 78.86 / 90.27 / 82.78* & -- & Referans (jnt* yasak) \\
v2 \texttt{encoder\_uniform} (17 ckpt) & 79.92 / 87.89 / 81.47 & 80.26 / 90.87 / 83.39 & -- & +1.54 / +4.92 / +3.14 \\
v3 \texttt{meta\_sym} (50 ckpt, 10 aile) & 82.08 / 91.95 / 86.33 & 82.91 / 96.00 / 89.11 & 85.61 & +4.19 / +10.05 / +8.86 \\
\textbf{v4 Distill-Only} (\texttt{meta\_sym} OOF) & \textbf{82.14} / 92.13 / 86.31 & \emph{(tek geçişli öğrenci)} & 86.27 & \emph{$\approx$ v3 50-ckpt} \\
v4 Clean \texttt{uniform} (non-distill) & 83.57 / 88.39 / 84.01 & 83.80 / 92.07 / 86.72 & 85.37 & +5.08 / +6.12 / +6.47 \\
v4 Clean \texttt{meta\_stack} & \textbf{84.75} / 90.90 / 86.96 & 84.83 / 94.33 / 89.34 & 86.14 & +6.11 / +8.38 / +9.09 \\
v4 Clean \texttt{meta\_sym\_bal} & 84.71 / 90.52 / 86.58 & 84.95 / 94.34 / 89.44 & 86.09 & +6.23 / +8.39 / +9.19 \\
\textbf{v4 Clean \texttt{two\_stage\_sym} (Ana Kazanan)} & \textbf{84.43} / 91.77 / 87.35 & 84.65 / 95.65 / 90.31 & \textbf{86.38} & +5.93 / +9.70 / +10.06 \\
v4 Clean \texttt{meta\_sym} (\emph{top ss OOF}) & 84.32 / \textbf{92.60} / \textbf{88.25} & \textbf{85.17} / \textbf{96.87} / \textbf{91.59} & 86.29 & +6.45 / +10.92 / +11.34 \\
\bottomrule
\end{tabularx}
\end{center}
\vspace{-2pt}
\noindent{\scriptsize\color{slate}\emph{Not:} v4 Temiz Ana (\texttt{--family\_mode non\_distill --auto\_oof\_gap}) damıtılmamış aileleri kullanır (\textbf{EN 14/14, ES 7/15, EU 9/16, Karma 11/13}). \texttt{v4\_distill\_only} satırı \emph{train indep OOF} kuralının seçtiği \texttt{meta\_sym} (\texttt{OOF 86.27}) sonucudur.}

\begin{center}
\vspace{-3pt}
\includegraphics[width=0.92\textwidth,height=8.4cm,keepaspectratio]{figs/fig2_per_track.png}
\vspace{-6pt}
\end{center}

\subsection*{3.2 Kulvar Bazlı Detaylı Sonuçlar (\texttt{Ana: v4 two\_stage\_sym})}
\vspace{-5pt}
\begin{center}
\setlength{\tabcolsep}{3.5pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}l c c c c@{}}
\toprule
\textbf{Kulvar (Seçili Aile)} & \textbf{İlk (\emph{indep})} & \textbf{v3 \texttt{meta\_sym} (\emph{indep} / \emph{ss})} & \textbf{v4 Ana \texttt{two\_stage\_sym} (\emph{indep} / \emph{ss})} & \textbf{Varsayımsal Sıra (\emph{ss})*} \\
\midrule
Track 1 — EN (14/14) & 83.66/89.89/86.64 & 85.75/92.42/89.89 \,|\, 86.81/96.03/92.78 & \textbf{86.81/91.70/89.17} \,|\, \textbf{86.99/94.95/92.42} {\scriptsize(NEG 64.6)} & F1 \#14 / Hard \textbf{\#4} \\
Track 2 — ES (7/15) & 78.78/87.36/80.51 & 82.85/92.42/87.00 \,|\, 83.76/96.39/89.89 & \textbf{84.61/92.78/88.09} \,|\, \textbf{84.51/96.39/90.61} {\scriptsize(NEG 63.8)} & F1 \#17 / Hard \#7 \\
Track 3 — EU (9/16) & 76.42/82.67/77.26 & 79.45/89.89/82.31 \,|\, 80.20/95.31/85.56 & \textbf{83.64/90.61/85.56} \,|\, \textbf{84.34/94.58/89.17} {\scriptsize(NEG 64.0)} & F1 \#9 / Hard \textbf{\#4} \\
Track 4 — Karma (11/13) & 76.02/83.87/76.59 & 80.26/93.08/86.10 \,|\, 80.86/96.27/88.21 & \textbf{82.66/92.00/86.58} \,|\, \textbf{82.75/96.69/89.05} {\scriptsize(NEG 62.5)} & F1 \#14 / Hard \textbf{\#5} \\
\bottomrule
\end{tabular}}
\end{center}
\noindent{\scriptsize\color{slate}\emph{*CodaBench \#18038 Varsayımsal Sıralama (henüz v4 gönderimi yapılmadı):} \texttt{results/codabench\_snapshot\_20261223.md} (67 ALL-4, 19 anomalili kayıt hariç \textbf{48 temiz}). Ana \texttt{two\_stage\_sym (ss)}: \textbf{\#13/\#6/\#5} (ham \#29/\#22/\#20; ES Hard \#7 eşitlik kuralıyla). Eşlikçi \texttt{meta\_sym (ss)} (\texttt{85.17/96.87/91.59}): EN \texttt{88.62/97.47/94.58}, ES \texttt{84.69/97.11/91.34}, EU \texttt{84.71/96.03/90.61}, MIX \texttt{82.66/96.87/89.83}; varsayımsal \textbf{\#11/\#2/\#3} (tek \%100 \texttt{adam\_wang} hariç \#1 Soft).}

\newpage

% ==================== SECTION 4 ====================
\secbar{4.}{v4'ün Bilimsel Keşifleri ve İstatistiksel Anlamlılık}

\begin{center}
\vspace{-3pt}
\includegraphics[width=0.98\textwidth,height=7.5cm,keepaspectratio]{figs/fig3_v4_breakthroughs.png}
\vspace{-4pt}
\end{center}

\sloppy
\begin{enumerate}[leftmargin=1.4em,itemsep=1.6pt,topsep=1pt]
  \item \textbf{Çeviri Köprüsü Evrimi (\texttt{MT v1 $\to$ v2 $\to$ v3}):} \texttt{NLLB-1.3B} ifadelerin \%45,8'ine (3.229/7.045) fazladan son nokta ekliyordu. \texttt{NLLB-3.3B} temizliğinde fazla nokta \textbf{\%0,0}'a inse de ham çıktıda \texttt{'0,2 por ciento' $\to$ '0,2\% by weight'} gibi parça tamamlama artıkları sürdü. \textbf{\texttt{MT v3}} (\texttt{Latxa-8B} EU$\to$EN + \texttt{Qwen2.5-14B} ES$\to$EN) ile \texttt{DeBERTa-v3-large-NLI} \emph{indep} F1 \textbf{77.7 $\to$ 79.2} olurken HardCons \textbf{78.5 $\to$ 77.9} (\emph{ss} F1 78.3$\to$78.5) oldu; eğitim ayarları da (\texttt{max\_len} 64 vs.\ 96) farklı olduğundan fark yalnız çeviriye bağlanamaz.
  \item \textbf{Baskça Uzmanı LLM Atılımı (\texttt{Latxa-Llama-3.1-8B-Instruct}):} Google Colab A100-40GB üzerinde \texttt{bf16} LoRA ile eğitilen \texttt{v4-latxa-8b-eu}, EU'da \texttt{roberta-eus} (\texttt{73.2}) üstüne \textbf{+8.3 F1} (\texttt{81.5 ind / 83.5 ss}) ekledi. Çok dilli \texttt{v4-latxa-8b-multi} ise tek model olarak \textbf{\texttt{83.8 F1}} (\emph{indep}) ile \texttt{v3} topluluğunu yalnız F1'de geçti (Soft 85.6 vs.\ 92.0, Hard 82.3 vs.\ 86.3).
  \item \textbf{Öğretmen Yankısı Gözlemi:} Damıtılmış öğrencileri öğretmenleriyle aynı \texttt{meta\_sym} stacker'a koymak, aynı sistem içinde \texttt{OOF}'u \textbf{\texttt{86.33 $\to$ 86.98}} şişirirken \emph{self-swap} \texttt{DEV F1}'i \textbf{\texttt{85.08 $\to$ 84.58}} düşürdü (anlamlılık testi olmayan gözlem; bu nedenle ikisi ayrıldı).
  \item \textbf{Otomatik OOF Aile Budaması (\texttt{--auto\_oof\_gap}):} İç içe 5-kat OOF taraması, İspanyolca'da 8 aileyi (yerel \texttt{v4-beto-xnli-es} \texttt{72.3 ind} dahil) otomatik eleyip \textbf{7/15} güçlü aile bıraktı.
  \item \textbf{Kural~1 Güvenli Öz-Damıtma:} Yalnız \emph{train} OOF \emph{self-swap} öğretmeninden eğitilen 4 hafif kodlayıcı (\emph{train indep OOF} kazananı \texttt{meta\_sym}, \texttt{OOF 86.27}), LLM sınıflandırıcı olmadan tek geçişte \textbf{\texttt{82.14 / 92.13 / 86.31}} ile 50 modelli \texttt{v3}'e eşdeğerdir (\emph{kulvar bazında anlamlı fark yok}; yeni ES/EU ifadeler için MT~v3 çevirmeni yine gerekir).
\end{enumerate}

\subsection*{4.1 Tamamlanan 11 Yeni v4 Ailesi (55/55 Koşu, 0 Hata) ve Bootstrap Testi}
\begin{center}
\scriptsize\renewcommand{\arraystretch}{1.02}
\begin{tabularx}{\textwidth}{@{}>{\ttfamily\scriptsize}l l c c c X@{}}
\toprule
\textbf{\sffamily v4 Ailesi (5/5 Kat)} & \textbf{Kaynak / Tür} & \textbf{Kapsam} & \textbf{DEV \emph{indep}} & \textbf{DEV \emph{ss}} & \textbf{Rol / Not} \\
\midrule
v4-latxa-8b-multi & Colab A100 (\texttt{bf16} LoRA) & ALL4 & \textbf{83.8}/85.6/\textbf{82.3} & 83.7/91.4/\textbf{85.8} & Yalnız F1'de $>$ v3 \\
v4-latxa-8b-eu & Colab A100 (\texttt{bf16} LoRA) & EU & 81.5/81.6/78.3 & \textbf{83.5}/91.0/85.6 & Baskça uzman atılımı \\
v4-qwen25-14b-native & Colab A100 (4-bit QLoRA) & ALL4 & 81.5/83.5/79.6 & 82.4/90.1/84.5 & ES \emph{ss} \textbf{86.5 F1} \\
v4-qwen25-14b-enpivot-mtv3 & Colab A100 (4-bit QLoRA) & ALL4 & 79.7/85.2/78.9 & 79.5/90.4/81.8 & MT~v3 LLM pivot \\
v4-deberta-large-nli-mtv3 & Colab A100 (Enc) & ALL4 & 79.2/84.5/77.9 & 78.5/88.9/80.4 & MT~v1'e +1.5 F1 \\
v4-deberta-large-tasksource-mtv3 & Colab A100 (Enc) & ALL4 & 78.2/85.7/77.8 & 78.3/89.8/80.2 & Geniş görev çeşitliliği \\
v4-beto-xnli-es & Yerel RTX (Enc) & ES & 72.3/76.5/67.1 & 72.9/87.4/73.6 & \texttt{auto\_oof\_gap} eledi \\
\midrule
v4-distill-deberta-large-mtv3 & Yerel RTX (Öz-Damıtma) & ALL4 & \textbf{78.9/87.9/80.3} & \emph{(indep)} & Soft +3.4 / Hard +2.4 \\
v4-distill-mdeberta-xnli-native & Yerel RTX (Öz-Damıtma) & ALL4 & 78.6/85.0/78.5 & \emph{(indep)} & Çok dilli hafif öğrenci \\
v4-distill-roberta-large-mtv3 & Yerel RTX (Öz-Damıtma) & ALL4 & 78.4/87.0/79.7 & \emph{(indep)} & Soft +3.8 / Hard +2.2 \\
v4-distill-xlmr-large-native & Yerel RTX (Öz-Damıtma) & ALL4 & 78.2/85.7/78.9 & \emph{(indep)} & ES \emph{indep} \textbf{82.1 / 92.4} \\
\bottomrule
\end{tabularx}
\end{center}
\noindent{\scriptsize\color{slate}\emph{Not:} \texttt{Qwen3-14B} (\texttt{enable\_thinking=False}, \texttt{lora\_delta=0.46}) 3/5 katta Colab kredisi 1.5 birime inince durduruldu; yarım koşular \texttt{results/\_incomplete/} altına taşınıp final ensemble dışında bırakıldı. \textbf{5.000 tekrarlı \texttt{pair\_id} kümeli bootstrap} (\texttt{v4\_clean\_summary.json}, \texttt{two\_stage\_sym} kazananı): \textbf{v2'ye göre} 4/4 kulvar anlamlı (\emph{indep}: +2.77..+5.85 F1, +2.89..+9.09 H, $p \le 0.0312$; \emph{ss}: +3.25..+5.94 F1, +5.78..+9.27 H, $p \le 0.0372$). \textbf{v3'e göre}: EU \textbf{+4.19 F1} (\emph{ind}, $p=0.0036$), \textbf{+4.14 F1 / +3.61 H} (\emph{ss}, $p=0.0044/0.0360$); Karma \textbf{+2.40 F1} (\emph{ind}, $p<0.0004$), \textbf{+1.88 F1} (\emph{ss}, $p=0.0048$).}

% ==================== SECTION 5: HANDOFF & STUDY KIT ====================
\newpage
\secbar{5.}{Hafta Sonu Çalışma Paketi, Kod Haritası ve Ajan Devir Notu}

\callout{blueacc}{bluebg}{%
  \sffamily\footnotesize
  \textbf{\color{navy}Zorunlu Kurallar (Başka Bir Yapay Zeka Ajanına Devrederken Asla Değiştirme):}
  \begin{itemize}[leftmargin=1.2em,itemsep=1pt,topsep=1.5pt]
    \item \textbf{Kural~1 (CodaBench \#18038):} Her tahmin yalnız o satırın $(a,b)$ ve dillerine dayanır; \texttt{joint}/\texttt{struct} \textbf{yasaktır}. Issue~\#3 yanıtı gelmezse güvenli varsayılan \texttt{indep} (veya 0-LLM damıtılmış \texttt{v4\_distill\_only}) paketidir.
    \item \textbf{PhrasIS yasağı \& Kural~6 beyanı:} Harici PhrasIS kullanılmaz. \texttt{description.txt} tüm açık HF modellerini, mimari aileleri ve erişim rejimini beyan eder.
    \item \textbf{Sıfır \texttt{dev} sızıntısı:} Ağırlıklar, aile budaması ve öğretmen seçimi yalnız 5-kat \texttt{train} OOF (\texttt{seed=42}) üzerindendir.
    \item \textbf{Git \& Depolama:} Repo yerel yazarı \texttt{kucukm21@itu.edu.tr}. Tüm büyük dosyalar/modeller \texttt{D:\textbackslash SemEval\textbackslash} altında tutulur; Git'e model ağırlığı konmaz.
  \end{itemize}
}

\subsection*{5.1 Teslim Edilen Final Dosyalar (25 Aralık 2026)}
\begin{center}
\footnotesize
\begin{tabularx}{\textwidth}{@{}>{\ttfamily}l X@{}}
\toprule
\textbf{\sffamily Dosya / Klasör} & \textbf{Ne İşe Yarar?} \\
\midrule
repo\textbackslash report\textbackslash build\textbackslash main.pdf & Final İngilizce ACL makale PDF'i (4 sayfa gövde + ekler, 11 sayfa, 0 hata) \\
repo\textbackslash report\textbackslash build\textbackslash main\_tr.pdf & Final Türkçe ACL makale PDF'i (4 sayfa gövde + ekler, 10 sayfa, 0 hata) \\
SEMEVAL\_ILERLEME\_VE\_KIYAS\_RAPORU.pdf & Bu belge: görsel kıyas, v1$\to$v4 özeti ve ajan devir rehberi \\
SONUCLAR\_VE\_ANALIZ\_V4.md & Final v4 teknik rapor, bootstrap p-değerleri, CodaBench ve Ocak test komutları \\
sunum\_ve\_calisma\_paketi\textbackslash & \texttt{01} Hocaya 12 slayt konuşma notu, \texttt{02} 15 zor soru--cevap, \texttt{03} mimari \& 2 saatlik çalışma haritası \\
metod\_dokumanlari\textbackslash\ (00--08) & Sıfırdan öğrenmek için 9 dokümanlık tam yöntem kütüphanesi (\texttt{08}: v4 Colab/MT~v3/damıtma) \\
repo\textbackslash results\textbackslash v4\_clean\_summary.json & Doğrulanmış final v4 (non-distill) tüm stratejiler ve 5.000 tekrarlı bootstrap çıktısı \\
repo\textbackslash results\textbackslash v4\_distill\_only\_summary.json & Bağımsız 4-kodlayıcı \texttt{indep} öz-damıtma sonuçları \\
SemEval\_FINAL\_v4\_Yedek\_20261225.zip & Modelsiz, CRC onaylı tam yedek arşivi (Google Drive \texttt{SemEval\_DiCoNLI\_v4/}'e yüklü) \\
\bottomrule
\end{tabularx}
\end{center}

\subsection*{5.2 Final Değerlendirme Takvimi ve Ocak 2027 Hazırlığı}
\begin{itemize}[leftmargin=1.3em,itemsep=1.6pt,topsep=1pt]
  \item \textbf{28 Aralık 2026:} Ders final raporu ve sunum teslimi (tüm PDF, sunum notu ve soru--cevaplar hazır).
  \item \textbf{10 Ocak 2027 02:59 GMT+3:} CodaBench Geliştirme fazı kapanışı (canlı format testi yapılabilir).
  \item \textbf{10--31 Ocak 2027 UTC:} Resmi Final Evaluation fazı (günde 1, toplam 10 gönderim; Şubat 2027 sistem makalesi).
  \item \textbf{Çıkarım komutu (\texttt{indep} güvenli varsayılan / Issue~\#3 olumluysa \texttt{selfswap}):}\\
    {\scriptsize\ttfamily HF\_HOME=D:\textbackslash SemEval\textbackslash hf\_cache python src\textbackslash predict\_submission\_v4.py --input\_dir data\textbackslash test \textbackslash\\
    --system\_config results\textbackslash v4\_clean\_best.json --mode indep --phase final}
\end{itemize}

\vspace{4pt}
\callout{purpleacc}{purplebg}{%
  \sffamily\scriptsize\textbf{\color{navy}Gelecek İyileştirme Fikirleri (v5 — İstenirse):} (1) \texttt{Qwen3-14B} kalan 2 katı (\texttt{f3, f4}) ve \texttt{Qwen2.5-32B}/\texttt{Llama-3.3-70B} eğitimi, (2) İspanyolca ve Karma kulvar \textsc{NegOth} F1 artışı için hedefe yönelik sert-negatif veri artırma, (3) 4-kodlayıcı öz-damıtmanın Baskça ve İspanyolca uzman öğrencileriyle genişletilmesi.
}

\vspace{2pt}
\callout{emerald}{mintbg}{%
  \sffamily\scriptsize\textbf{\color{navy}Doğrulama Notu:} Bu rapordaki tüm v1--v4 metrikleri doğrudan diskteki \texttt{v4\_clean\_summary.json}, \texttt{v4\_distill\_only\_summary.json}, \texttt{v3\_summary.json} ve \texttt{v2\_summary.json} dosyalarından doğrulanmıştır; 11 yeni v4 ailesinin tamamı (55/55 kat) eksiksizdir ve 7 yarım/iptal edilmiş deneme klasörü \texttt{results/\_incomplete/} altında izole edilmiştir.
}

\end{document}
"""


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    BUILD_DIR.mkdir(parents=True, exist_ok=True)

    f1 = make_fig1_progression()
    f2 = make_fig2_per_track()
    f3 = make_fig3_v4_breakthroughs()
    f4 = make_fig4_pipeline_arch()
    print("Generated figs:", f1.name, f2.name, f3.name, f4.name, flush=True)

    tex_path = OUT_DIR / "ilerleme_raporu.tex"
    tex_path.write_text(TEX_CONTENT, encoding="utf-8")

    cmd = [
        str(TECTONIC),
        "-X", "compile",
        str(tex_path),
        "--outdir", str(BUILD_DIR),
    ]
    res = subprocess.run(cmd, cwd=str(OUT_DIR), capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        print("TECTONIC FAILED rc=", res.returncode)
        print("STDOUT:", res.stdout[-2000:])
        print("STDERR:", res.stderr[-2000:])
        raise SystemExit(res.returncode)

    built_pdf = BUILD_DIR / "ilerleme_raporu.pdf"
    shutil.copy2(built_pdf, FINAL_PDF)
    print(f"SUCCESS! PDF written to {FINAL_PDF} ({FINAL_PDF.stat().st_size:,} bytes)", flush=True)
    if res.stderr.strip():
        print("Tectonic notes/warnings:\n" + res.stderr.strip()[-1500:])


if __name__ == "__main__":
    main()
