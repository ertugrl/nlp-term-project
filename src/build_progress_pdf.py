"""Generate beginner-friendly + agent-handoff Turkish progress & comparison PDF.

Builds 4 high-resolution (300 DPI) matplotlib charts and compiles an A4 XeLaTeX
report with Tectonic to:
    D:\\SemEval\\SEMEVAL_ILERLEME_VE_KIYAS_RAPORU.pdf

Uses ONLY verified final numbers from disk (report/tables/main.tex, results/v2_summary.json,
results/pipeline_v3_status.md, results/v3_summary.json — 10 families / 50 checkpoints).
Does NOT touch GPU or running background training.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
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
BG_SOFT = "#F8FAFC"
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
    """4-Track Average progression across F1, SoftCons, HardCons (indep & selfswap)."""
    labels = [
        "İlk Rapor\n(indep)",
        "İlk Rapor\n(yasak joint*)",
        "v2\n(17 ckpt, ind)",
        "v2\n(17 ckpt, ss)",
        "v3 8-Aile\n(meta, ind)",
        "v3 8-Aile\n(meta, ss)",
        "v3 10-Aile\n(meta_sym, ind)",
        "v3 10-Aile\n(meta_sym, ss)",
    ]
    f1   = [78.72, 78.86, 79.92, 80.26, 82.09, 81.94, 82.08, 82.91]
    soft = [85.95, 90.27, 87.89, 90.87, 89.80, 93.40, 91.95, 96.00]
    hard = [80.25, 82.78, 81.47, 83.39, 83.94, 86.09, 86.33, 89.11]
    colors = [GRAY_BAR, "#CBD5E1", "#60A5FA", BLUE, "#2DD4BF", TEAL, "#34D399", EMERALD]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4), constrained_layout=True)
    panels = [
        (axes[0], "Ağırlıklı F1 (%)\n[Doğru sınıflandırma]", f1, (75, 85.8), "+4.19", "+4.05"),
        (axes[1], "SoftCons (%)\n[Yön tutarlılığı]", soft, (82, 99.2), "+10.05", "+5.73"),
        (axes[2], "HardCons (%)\n[İki yön de doğru]", hard, (76, 92.2), "+8.86", "+6.33"),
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
            fw = "bold" if i >= 6 else "normal"
            ax.text(b.get_x() + b.get_width() / 2, v + (ylim[1] - ylim[0]) * 0.015,
                    f"{v:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight=fw, color=NAVY)
        # Delta pill vs First Report (v3 self-swap)
        ax.text(
            0.98, 0.96,
            f"ss vs ilk ind: {d_ind}\nss vs yasak jnt*: {d_jnt}",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.0, fontweight="bold",
            color=NAVY,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#ECFDF5", edgecolor=EMERALD, linewidth=0.9),
        )

    fig.suptitle(
        "4 Kulvar Ortalaması Gelişimi: İlk Rapor (8856901.pdf) → v2 → v3 Final (50/50 Checkpoint)",
        fontsize=12.8, fontweight="bold", color=NAVY, y=1.10,
    )
    out = FIG_DIR / "fig1_progression.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig2_per_track() -> Path:
    """2x2 per-track comparison: İlk Rapor indep vs v2 indep vs v3 Final 10-Aile meta_sym (ind & ss)."""
    tracks = {
        "Track 1 — İngilizce (EN)": {
            "ilk_i": [83.66, 89.89, 86.64],
            "v2_i":  [84.04, 90.97, 86.28],
            "v3_i":  [85.75, 92.42, 89.89],
            "v3_s":  [86.81, 96.03, 92.78],
        },
        "Track 2 — İspanyolca (ES)": {
            "ilk_i": [78.78, 87.36, 80.51],
            "v2_i":  [80.48, 89.53, 82.67],
            "v3_i":  [82.85, 92.42, 87.00],
            "v3_s":  [83.76, 96.39, 89.89],
        },
        "Track 3 — Baskça (EU)": {
            "ilk_i": [76.42, 82.67, 77.26],
            "v2_i":  [78.34, 85.92, 79.42],
            "v3_i":  [79.45, 89.89, 82.31],
            "v3_s":  [80.20, 95.31, 85.56],
        },
        "Track 4 — Karma (6 Dil Çifti)": {
            "ilk_i": [76.02, 83.87, 76.59],
            "v2_i":  [76.82, 85.14, 77.50],
            "v3_i":  [80.26, 93.08, 86.10],
            "v3_s":  [80.86, 96.27, 88.21],
        },
    }
    metrics = ["Ağırlıklı F1", "SoftCons", "HardCons"]
    x = np.arange(3)
    w = 0.19

    fig, axes = plt.subplots(2, 2, figsize=(12.4, 7.6), constrained_layout=True)
    series = [
        ("ilk_i", "İlk Rapor (indep)", GRAY_BAR),
        ("v2_i",  "v2 encoder_uniform (indep)", "#60A5FA"),
        ("v3_i",  "v3 10-Aile meta_sym (indep)", TEAL),
        ("v3_s",  "v3 10-Aile meta_sym (self-swap)", EMERALD),
    ]
    for ax, (tname, data) in zip(axes.flat, tracks.items()):
        for idx, (k, lbl, col) in enumerate(series):
            vals = data[k]
            bars = ax.bar(x + (idx - 1.5) * w, vals, width=w, label=lbl, color=col, edgecolor="white", linewidth=0.6, zorder=3)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.1f}",
                        ha="center", va="bottom", fontsize=6.5, fontweight="bold" if idx >= 2 else "normal", color=NAVY)
        df1 = data["v3_s"][0] - data["ilk_i"][0]
        dhc = data["v3_s"][2] - data["ilk_i"][2]
        ax.set_title(tname, fontsize=11, fontweight="bold", color=NAVY, pad=8)
        ax.text(
            0.02, 0.96,
            f"v3 (ss) vs İlk (ind): F1 {df1:+.2f} | Hard {dhc:+.2f}",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.6, fontweight="bold", color=NAVY,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#F0FDFA", edgecolor=TEAL, linewidth=0.8),
        )
        ax.set_xticks(x)
        ax.set_xticklabels(metrics, fontsize=9.2, fontweight="bold", color="#334155")
        ax.set_ylim(71, 102.5)
        ax.grid(axis="y", color=LIGHT_GRAY, linestyle="--", linewidth=0.7, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="y", labelsize=8.5, colors="#475569")

    handles, lbls = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, lbls, loc="upper center", bbox_to_anchor=(0.5, 1.05), ncol=4, frameon=False, fontsize=9.2)
    fig.suptitle(
        "Kulvar Bazında Karşılaştırma: EN, ES, EU ve Karma (dev, %)",
        fontsize=13, fontweight="bold", color=NAVY, y=1.10,
    )
    out = FIG_DIR / "fig2_per_track.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig3_qwen_rescue() -> Path:
    """Qwen2.5-3B bug-fix rescue & reversal-curse demonstration."""
    cats = [
        "0-shot\n(4-bit,\nALL4)",
        "v2 Hatalı\nQLoRA\n(2 ep, ALL4)",
        "v3 EN-Pivot\n5-Kat\n(ALL4)",
        "v3 EN-Pivot\n5-Kat\n(Track 4)",
        "v3 Native\n5-Kat\n(Track 2 ES)",
        "v3 Native\n5-Kat\n(Track 1 EN)",
    ]
    f1_ind  = [24.0, 53.0, 79.1, 77.7, 82.2, 84.8]
    f1_ss   = [28.3, 57.8, 80.4, 79.3, 83.4, 86.9]
    hc_ind  = [4.6,  39.5, 76.9, 74.6, 80.5, 83.4]
    hc_ss   = [22.9, 63.2, 82.9, 81.2, 86.3, 90.3]

    x = np.arange(len(cats))
    w = 0.34
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9), constrained_layout=True)

    for ax, title, a_ind, a_ss, c_ind, c_ss in [
        (axes[0], "Ağırlıklı F1 (%)", f1_ind, f1_ss, "#93C5FD", BLUE),
        (axes[1], "HardCons (%) — Ters-Çevirme Etkisi", hc_ind, hc_ss, "#FCD34D", AMBER),
    ]:
        b1 = ax.bar(x - w/2, a_ind, width=w, color=c_ind, label="indep (tek geçiş)", edgecolor="white", zorder=3)
        b2 = ax.bar(x + w/2, a_ss, width=w, color=c_ss, label="self-swap (simetrik)", edgecolor="white", zorder=3)
        for bi, vi in zip(b1, a_ind):
            ax.text(bi.get_x() + bi.get_width()/2, vi + 1.2, f"{vi:.1f}", ha="center", va="bottom", fontsize=7.0, color="#334155")
        for bi, vi, d in zip(b2, a_ss, np.array(a_ss) - np.array(a_ind)):
            ax.text(bi.get_x() + bi.get_width()/2, vi + 1.2, f"{vi:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=NAVY)
            if title.startswith("HardCons"):
                ax.text(bi.get_x() + bi.get_width()/2, vi + 5.0, f"+{d:.1f}", ha="center", va="bottom", fontsize=6.4, color=CORAL, fontweight="bold")
        ax.set_title(title, fontsize=11, fontweight="bold", color=NAVY, pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(cats, fontsize=7.3, color="#334155")
        ax.set_ylim(0, 105)
        ax.grid(axis="y", color=LIGHT_GRAY, linestyle="--", linewidth=0.7, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    fig.suptitle(
        "Qwen2.5-3B-Instruct Kurtarılması: Hatalı Başlık Düzeltmesi ve Ters-Çevirme Laneti (dev, %)",
        fontsize=12.8, fontweight="bold", color=NAVY, y=1.09,
    )
    out = FIG_DIR / "fig3_qwen_rescue.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig4_pipeline_arch() -> Path:
    """Clean evolution & architecture diagram: İlk Rapor -> v2 -> v3."""
    fig, ax = plt.subplots(figsize=(13.6, 5.0))
    ax.set_xlim(0, 108)
    ax.set_ylim(0, 48)
    ax.axis("off")

    def draw_card(x, y, w, h, title, title_bg, body_lines, border_col, footer_lines):
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.5,rounding_size=1.2",
                             facecolor="#F8FAFC", edgecolor=border_col, linewidth=1.6, zorder=2)
        ax.add_patch(box)
        hdr = FancyBboxPatch((x, y + h - 6.0), w, 6.0, boxstyle="round,pad=0.5,rounding_size=1.0",
                             facecolor=title_bg, edgecolor=title_bg, linewidth=0.8, zorder=3)
        ax.add_patch(hdr)
        ax.text(x + w / 2, y + h - 3.0, title, ha="center", va="center",
                color="white", fontsize=10.2, fontweight="bold", zorder=4)
        cur_y = y + h - 9.0
        for line in body_lines:
            ax.text(x + 1.3, cur_y, line, ha="left", va="top", color="#1E293B", fontsize=7.8, zorder=4)
            cur_y -= 3.55
        pill = FancyBboxPatch((x + 1.1, y + 1.2), w - 2.2, 6.6,
                              boxstyle="round,pad=0.25,rounding_size=0.8",
                              facecolor=title_bg, alpha=0.11, edgecolor=border_col, linewidth=0.9, zorder=3)
        ax.add_patch(pill)
        ax.text(x + w / 2, y + 5.7, footer_lines[0], ha="center", va="center",
                color=NAVY, fontsize=7.5, fontweight="bold", zorder=4)
        ax.text(x + w / 2, y + 2.9, footer_lines[1], ha="center", va="center",
                color=NAVY, fontsize=7.5, fontweight="bold", zorder=4)

    draw_card(
        1.5, 4.2, 29.0, 38.0,
        "1. İLK RAPOR (8856901.pdf)", SLATE,
        [
            "• Tek aile: mDeBERTa / XLM-R base",
            "• MD5 doğrulama dilimi (%19.5 NEG)",
            "• Ayarsız tutarlılık kaybı (λ = 1.0)",
            "• Model ağırlıkları kaydedilmedi",
            "• Test ZIP gönderim kodu yok",
            "• Yasak: dosya-içi joint eşleştirme",
        ],
        SLATE,
        ("indep: 78.7 / 86.0 / 80.2", "joint*: 78.9 / 90.3 / 82.8"),
    )

    draw_card(
        39.5, 4.2, 29.0, 38.0,
        "2. v2 SİSTEMİ (58 Koşu, Yedekli)", BLUE,
        [
            "• CodaBench Kural 1 uyumlu ayrım",
            "  (indep / self-swap / analitik joint)",
            "• Tabakalı pair_id val (%15.8 NEG)",
            "• fp32 ana + bf16 autocast düzeltmesi",
            "• 6 kodlayıcı + Qwen (2 hatalı bug)",
            "• Resmi ZIP hattı doğrulandı",
        ],
        BLUE,
        ("indep: 79.9 / 87.9 / 81.5", "self-swap: 80.3 / 90.9 / 83.4"),
    )

    draw_card(
        77.5, 4.2, 29.0, 38.0,
        "3. v3 SİSTEMİ (50/50 Final)", EMERALD,
        [
            "• 5-Kat CV (%100 train OOF verisi)",
            "• NLLB-200 EN-Pivot (7.045 ifade)",
            "• 3 EN-pivot Large + 5 çok dilli enc.",
            "• Düzeltilmiş Qwen-3B (next-token)",
            "  → Native 5/5 + EN-Pivot 5/5 OK",
            "• Simetrik OOF Meta-Stacking (0 sızıntı)",
        ],
        EMERALD,
        ("indep: 82.1 / 92.0 / 86.3", "self-swap: 82.9 / 96.0 / 89.1"),
    )

    ax.annotate("", xy=(38.6, 23.0), xytext=(31.4, 23.0),
                arrowprops=dict(arrowstyle="-|>,head_width=0.5,head_length=0.75", color=BLUE, lw=2.3))
    ax.text(35.0, 25.0, "+1.2 F1\n+1.2 Hard", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=BLUE)

    ax.annotate("", xy=(76.6, 23.0), xytext=(69.4, 23.0),
                arrowprops=dict(arrowstyle="-|>,head_width=0.5,head_length=0.75", color=EMERALD, lw=2.3))
    ax.text(73.0, 25.0, "+2.2 F1\n+4.9 Hard", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=EMERALD)

    ax.text(54.0, 45.2, "DiCo-NLI (SemEval-2027 Task 2) Mimari ve Doğruluk Evrimi — Tek RTX 5060 (8 GB VRAM)",
            ha="center", va="center", fontsize=12.8, fontweight="bold", color=NAVY)
    ax.text(54.0, 1.4, "*joint = test dosyasında ters satırı metin eşleştirerek bulma (CodaBench Kural 1'e aykırıdır; yalnız analitik kıyas için gösterilmiştir).   Tüm modeller D:\\SemEval\\ altındadır.",
            ha="center", va="center", fontsize=7.4, color=SLATE, style="italic")

    out = FIG_DIR / "fig4_pipeline_arch.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


TEX_CONTENT = r"""\documentclass[10pt,a4paper]{article}

\usepackage[top=1.25cm,bottom=1.4cm,left=1.45cm,right=1.45cm]{geometry}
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
\definecolor{slate}{HTML}{475569}
\definecolor{softbg}{HTML}{F1F5F9}
\definecolor{mintbg}{HTML}{ECFDF5}
\definecolor{amberbg}{HTML}{FFFBEB}
\definecolor{bluebg}{HTML}{EFF6FF}
\definecolor{borderc}{HTML}{CBD5E1}

\hypersetup{
  colorlinks=true,
  linkcolor=navy,
  urlcolor=blueacc,
  pdftitle={DiCo-NLI (SemEval-2027 Task 2) İlerleme ve Kıyaslama Ara Raporu},
  pdfauthor={ITU DiCo-NLI Çalışma Grubu}
}

\pagestyle{fancy}
\fancyhf{}
\renewcommand{\headrulewidth}{0.4pt}
\fancyhead[L]{\sffamily\footnotesize\color{slate}DiCo-NLI (SemEval-2027 Task 2) — Final İlerleme ve Kıyaslama Raporu}
\fancyhead[R]{\sffamily\footnotesize\color{slate}23 Aralık 2026 \textbullet\ Final Durum: 50/50 Checkpoint}
\fancyfoot[L]{\sffamily\footnotesize\color{slate}Tüm modeller ve önbellekler: \texttt{D:\textbackslash SemEval\textbackslash}}
\fancyfoot[R]{\sffamily\footnotesize\color{slate}Sayfa \thepage}

\setlength{\parindent}{0pt}
\setlength{\parskip}{3.2pt}

\newcommand{\kpicard}[4]{%
  \fcolorbox{#1}{white}{%
    \parbox[t][1.95cm][c]{0.228\textwidth}{%
      \centering
      {\sffamily\scriptsize\bfseries\color{slate}#2}\\[3pt]
      {\sffamily\Large\bfseries\color{#1}#3}\\[3pt]
      {\sffamily\scriptsize\color{#4}\textbf{\strut}}
    }%
  }%
}
\newcommand{\kpicardsub}[4]{%
  \fcolorbox{#1}{white}{%
    \parbox[t][1.95cm][c]{0.228\textwidth}{%
      \centering
      {\sffamily\scriptsize\bfseries\color{slate}#2}\\[3pt]
      {\sffamily\Large\bfseries\color{#1}#3}\\[3pt]
      {\sffamily\scriptsize\color{slate}#4}
    }%
  }%
}
\newcommand{\callout}[3]{%
  \vspace{3pt}
  \noindent\fcolorbox{#1}{#2}{%
    \parbox{\dimexpr\textwidth-2\fboxsep-2\fboxrule\relax}{\vspace{3pt}#3\vspace{3pt}}%
  }\vspace{4pt}
}
\newcommand{\secbar}[2]{%
  \vspace{8pt}
  \noindent{\color{navy}\rule{\textwidth}{1.2pt}}\\[2pt]
  {\sffamily\large\bfseries\color{navy}#1\quad}{\sffamily\normalsize\color{slate}#2}\\[3pt]
}

\begin{document}

% ==================== BANNER HEADER ====================
\noindent\colorbox{navy}{%
  \parbox{\dimexpr\textwidth-2\fboxsep\relax}{%
    \vspace{10pt}\hspace{8pt}%
    \parbox{\dimexpr\textwidth-2\fboxsep-16pt\relax}{%
      {\sffamily\scriptsize\bfseries\color{cyan!40!white}SEMEVAL-2027 TASK 2 (DiCo-NLI) \textbullet\ BAŞTAN SONA KARŞILAŞTIRMA \& AJAN DEVİR RAPORU}\\[5pt]
      {\sffamily\LARGE\bfseries\color{white}İlk Rapordan (\texttt{8856901.pdf}) v3 Sistemine:\\Nasıl İyileştirdik ve Ne Kadar Artırdık?}\\[6pt]
      {\sffamily\small\color{white!85!black}Bu belge, projeyi hiç bilmeyen bir okuyucunun bile tek bakışta anlayabileceği sade bir özet ve başka yapay zeka ajanlarına doğrudan okutulabilecek eksiksiz teknik devir (handoff) belgesi olarak hazırlanmıştır.}\\[6pt]
      {\sffamily\scriptsize\color{white!75!black}\textbf{Tarih:} 23 Aralık 2026 \quad|\quad \textbf{Donanım:} Tek NVIDIA RTX 5060 (8\,GB VRAM) \quad|\quad \textbf{Durum:} 10/10 Aile (50/50 Model) Tamamlandı, 0 Hata}
    }%
    \vspace{10pt}
  }%
}

\vspace{8pt}

% ==================== KPI CARDS ====================
\noindent
\kpicardsub{emerald}{4-KULVAR F1 ARTIŞI (ss)}{\textbf{+4.19 puan}}{78.72 $\to$ 82.91 (ind: \textbf{+3.36})}\hfill
\kpicardsub{teal}{HARDCONS ARTIŞI (ss)}{\textbf{+8.86 puan}}{80.25 $\to$ 89.11 (ind: \textbf{+6.08})}\hfill
\kpicardsub{blueacc}{KARMA KULVAR (Track 4)}{\textbf{+11.62 Hard}}{76.59 $\to$ 88.21 (ind: \textbf{86.10})}\hfill
\kpicardsub{emerald}{EĞİTİM DURUMU}{\textbf{50 / 50 OK}}{0 hata \textbullet\ 10/10 aile bitti}

\vspace{5pt}

\callout{emerald}{mintbg}{%
  \sffamily\small\textbf{\color{navy}Tek Paragrafta Özet:} İlk verdiğiniz ara rapor (\texttt{8856901.pdf}) yalnızca tek tip küçük dil kodlayıcıları kullanıyor ve yarışma kurallarına aykırı olan \emph{dosya içi eşleştirme (joint decoding)} yöntemine dayanıyordu. Yaptığımız \textbf{v2} ve \textbf{v3} çalışmalarıyla hem tüm yarışma kurallarına uyduk hem de 10 farklı model ailesini (50 beş-katlı checkpoint), çeviri köprüsünü (EN-Pivot), düzeltilmiş 3B boyutunda bir LLM'i (\texttt{Qwen2.5-3B}) ve simetrik karar birleştiriciyi (OOF meta-stacking) tek bir 8\,GB ekran kartında birleştirdik. Sonuç olarak, \textbf{\%100 kurala uygun tek geçişli tahminde (indep)} bile ilk raporun \textbf{yasak} yöntemini \textbf{+3.22 F1, +1.68 SoftCons ve +3.55 HardCons} puan geride bıraktık (\emph{self-swap} ile \textbf{+4.05 F1, +5.73 SoftCons, +6.33 HardCons}!).
}

% ==================== SECTION 1 ====================
\secbar{1.}{Hiç Bilmeyen Biri İçin: Bu Görev Nedir?}

Bilgisayara \textbf{sıralı iki kısa ifade} veriyoruz: $(a, b)$. Sistemin görevi, bu iki ifade arasındaki \textbf{yönlü anlam ilişkisini} dört sınıftan birine atamaktır:

\begin{center}
\small
\begin{tabularx}{\textwidth}{@{}>{\bfseries}l l X@{}}
\toprule
Etiket & Anlamı & Günlük Hayat Örneği \\
\midrule
\textsc{Eq} (Eşdeğerlik) & İki ifade aynı şeyi söyler & ``Köpek havladı'' $\leftrightarrow$ ``Bir köpek havlama sesi çıkardı'' \\
\textsc{Fwd} (İleri Kapsama) & $a$ daha özeldir, $b$'yi kapsar & ``\textbf{Beyaz köpek}'' $\to$ ``\textbf{Köpek}'' (Beyaz köpekse kesinlikle köpektir) \\
\textsc{Bwd} (Geri Kapsama) & $b$ daha özeldir, $a$'yı kapsar & ``\textbf{Köpek}'' $\leftarrow$ ``\textbf{Beyaz köpek}'' (Sırayı değiştirince etiket tersine döner!) \\
\textsc{NegOth} (Diğer) & İlgisiz, zıt veya zayıf ilişki & ``Beyaz köpek'' / ``Kırmızı araba'' \\
\bottomrule
\end{tabularx}
\end{center}

\textbf{Ters-çevirme kuralı (simetri testi):} Bir model ``\emph{Beyaz köpek} $\to$ \emph{Köpek}'' için \textsc{Fwd} diyorsa, ifadelerin yerini değiştirdiğimizde (``\emph{Köpek}, \emph{Beyaz köpek}'') mutlaka \textsc{Bwd} demelidir. \textsc{Eq} ise iki yönde de \textsc{Eq} kalmalıdır. Modellerin en çok zorlandığı nokta tam olarak budur (\emph{ters-çevirme laneti / reversal curse}).

\begin{itemize}[leftmargin=1.2em,itemsep=2pt]
  \item \textbf{4 Kulvar (Track):} Track~1 İngilizce (\textbf{EN}), Track~2 İspanyolca (\textbf{ES}), Track~3 Baskça (\textbf{EU}), Track~4 Karma (\textbf{6 dil çifti}: EN$\leftrightarrow$ES, EN$\leftrightarrow$EU, ES$\leftrightarrow$EU). Eğitim verisi: Track~1--3'te 3.042'şer satır, Track~4'te 18.252 satır. \emph{Dev} doğrulama: Track~1--3'te 660'şar satır, Track~4'te 3.960 satır.
  \item \textbf{3 Resmi Puan (hepsi \% olarak, yüksek = iyi):}
  \begin{enumerate}[leftmargin=1.4em,itemsep=1pt]
    \item \textbf{Ağırlıklı F1:} Genel olarak 4 sınıfı ne kadar doğru tahmin ettik?
    \item \textbf{SoftCons (Yön Tutarlılığı):} Doğru olup olmadığına bakmadan, model iki yönü \emph{birbiriyle çelişmeden} yanıtladı mı? \emph{(Uyarı: Hep \textsc{Eq} diyen aptal bir model bile \%100 SoftCons alır; tek başına yanıltıcıdır.)}
    \item \textbf{HardCons (Çifte Doğruluk):} Hem $(a,b)$ \textbf{hem de} tersi $(b,a)$ aynı anda \textbf{doğru} bilindi mi? \emph{(En zor ve en anlamlı ölçüttür.)}
  \end{enumerate}
\end{itemize}

% ==================== SECTION 2 ====================
\secbar{2.}{İlk Raporda (\texttt{8856901.pdf}) Yakalanan 5 Kritik Sorun ve Çözümlerimiz}

İlk raporunuzdaki sonuçları resmi CodaBench şartnamesi ve kod deposuyla denetlediğimizde, sistemin o haliyle yarışmaya \textbf{gönderilemeyeceğini} ve geliştirilmeye çok açık olduğunu tespit ettik:

\begin{center}
\small
\begin{tabularx}{\textwidth}{@{}>{\bfseries}p{3.0cm} X X@{}}
\toprule
İlk Rapordaki Sorun & Neden Önemliydi? & Biz Nasıl Çözdük? \\
\midrule
1. Yasak \emph{joint decoding} & CodaBench Kural~1: Tahmin yalnız o satırın iki ifadesine bakabilir. Ters satırı test dosyasında arayıp eşleştirmek yasaktır. & Üç rejimi ayırdık: \textbf{\emph{indep}} (\%100 kurala uygun tek geçiş), \textbf{\emph{self-swap}} (dosyaya bakmadan yalnız kendi $(a,b)$ ve $(b,a)$ çiftini puanlar; Issue~\#3 yanıtı beklemede) ve analitik \textbf{\emph{joint}} (gönderimde yasak). \\
2. Kaydedilmemiş ağırlıklar & İlk 54 koşuda eğitilmiş model dosyaları diske yazılmamıştı; test setine tahmin üretilemiyordu. & Tüm v2 (33 klasör) ve v3 (50 klasör) ağırlıkları \texttt{D:\textbackslash SemEval\textbackslash repo\textbackslash models\textbackslash} altında \texttt{bf16} safetensors / LoRA olarak saklandı. \\
3. Gönderim ZIP hattı yok & Etiketsiz test dosyasını okuyup resmi şemaya göre ZIP üreten kod bulunmuyordu. & \texttt{predict\_submission.py} (v2) ve \texttt{predict\_submission\_v3.py} (v3) yazıldı; şema, satır sayısı, düz ZIP ve \texttt{description.txt} doğrulandı. \\
4. Veri dilimi sapması ve \emph{O2} & Eski MD5 doğrulama diliminde \textsc{NegOth} oranı \%19,5'e kaymıştı; ayrıca kamu dosyalarında \textsc{NegOth} tek satır olduğu için \emph{joint} asimetri yaratıyordu. & Tabakalı 5-kat \texttt{pair\_id} bölümü kuruldu (val/fit \textsc{NegOth} \%15,6--15,8). \emph{self-swap} \textsc{NegOth} dahil her satıra eşit uygulandı. \\
5. Tek mimari ve $\lambda=1.0$ & Yalnız küçük kodlayıcılar ve ayarsız tutarlılık ağırlığı ($\lambda=1.0$) kullanıldığı için doğruluk tavan yapmıştı. & $\lambda$ tarandı ($\lambda\in\{0.1,0.3\}$ en iyisi); 10 farklı model ailesi (büyük EN-pivot, çok dilli, Baskça, cross-encoder ve QLoRA LLM) birleştirildi. \\
\bottomrule
\end{tabularx}
\end{center}

\vspace{2pt}
\begin{center}
\includegraphics[width=0.82\textwidth]{figs/fig4_pipeline_arch.png}
\end{center}

% ==================== SECTION 3 ====================
\secbar{3.}{Artırımı Nasıl ve Neden Sağladık? (Adım Adım Yenilikler)}

\begin{enumerate}[leftmargin=1.4em,itemsep=0.8pt,topsep=1pt]
  \item \textbf{Hassasiyet Hatasının (AdamW Donması) Düzeltilmesi (\texttt{v2}):} Ekran kartı belleğinden tasarruf için ana ağırlıkları \texttt{bfloat16} olarak yüklemek, küçük öğrenme oranlarında ($\sim 10^{-5}$) güncellemelerin sıfıra yuvarlanmasına yol açıyordu. Ağırlıkları \texttt{fp32} tutup hesabı \texttt{bf16 autocast} ile yaparak tek seed'de \textbf{68.3/70.2 $\to$ 75.5/77.1} sıçraması sağladık.
  \item \textbf{Dengeli Eğitim Sinyalleri ve $\lambda$ Taraması (\texttt{v2}--\texttt{v3}):} İlk rapordaki ayarsız $\lambda=1.0$ ağırlığı F1 puanını 0.5 düşürüyordu. Kontrollü tarama sonucunda $\lambda\in\{0.1, 0.3\}$ seçildi; \emph{ters \textsc{NegOth} artırması} (ağırlık 0.35), \emph{Jensen--Shannon tutarlılık kaybı} (1 epoch ısınma), iki yardımcı başlık (\emph{tersinir mi?}, \emph{eşdeğer mi?}), \emph{katman bazlı öğrenme oranı azaltma (LLRD)} ve \emph{etiket yumuşatma (0.05)} eklendi.
  \item \textbf{5-Kat Çapraz Doğrulama (\texttt{v3}):} Eskiden verinin \%10'u hiç eğitim görmüyordu. \texttt{pair\_id} bazında paylaşılan 5-kat bölüm sayesinde tüm modeller eğitim verisinin \textbf{\%100'ünü} kapsayan tarafsız \emph{out-of-fold (OOF)} tahminleri üretti.
  \item \textbf{Örnek Başına İngilizce Çeviri Köprüsü (NLLB-200 EN-Pivot, \texttt{v3}):} İspanyolca ve Baskça verilerdeki her benzersiz ifade, başka satırlara bakmadan (Kural~1 uyumlu) \texttt{facebook/nllb-200-distilled-1.3B} ile İngilizceye çevrilip önbelleğe alındı (\textbf{7.045/7.045 ifade, \%100 kapsama}). Böylece çok güçlü İngilizce NLI modelleri (\texttt{DeBERTa-v3-large}, \texttt{Tasksource}, \texttt{RoBERTa-large}) ve \texttt{Qwen2.5-3B} doğrudan 4 kulvarın hepsinde çalışabildi. \emph{Tespit edilen çeviri kusuru (gelecek v4 notu):} Çevirilerin \%45,8'i (3.229/7.045) sonda nokta içeriyor ve bağlamsız tek kelime belirsizliği (\texttt{'papa'} $\to$ \texttt{'Dad , please .'}) oluşabiliyor; çok dilli modellerle birleşim bu hatayı doğal olarak telafi ediyor.
  \item \textbf{\texttt{Qwen2.5-3B-Instruct} LLM'deki İki Kritik Hatanın Çözülmesi (\texttt{v3}):} İlk denemede (\texttt{v2}) LLM'in sınıflandırma başlığı rastgele başlatılmış ve \texttt{gradient checkpointing} yüzünden LoRA katmanlarına gradyan akmamıştı (2 epoch sonra yalnız \textbf{53.0 F1 / 39.5 HardCons}). \texttt{v3}'te modelin kendi ön eğitimli sözlük kafasından doğrudan \texttt{\{A, B, C, D\}} sonraki-token olasılıklarını aldık ve \texttt{enable\_input\_require\_grads()} ekleyip her katta \texttt{lora\_delta > 0} doğrulaması yaptık ($\sim 0.35$). Sonuç: \textbf{yalnız 1 epoch'ta} tek başına Track~1'de \textbf{86.86 F1 / 90.25 HardCons} ve Track~2'de \textbf{83.40 F1 / 86.28 HardCons} (\emph{self-swap})! EN-Pivot \texttt{Qwen2.5-3B} ise 5-kat ortalamasında Track~4'ü \textbf{54.0 $\to$ 77.7 F1 (\emph{ss}: 79.3)} seviyesine sıçrattı.
  \item \textbf{Ters-Çevirme Eşdeğerli OOF Meta-Stacking (\texttt{v3}):} Modelleri düz ortalama ile birleştirmek yerine, \emph{dev verisine hiç dokunmadan} (sıfır sızıntı, iç içe 5-kat CV), her ailenin log-olasılıkları, belirsizliği (entropi), modeller arası sapma ve yalnız o satırdan hesaplanan 6 simetrik yüzey özelliğini (uzunluk oranı, Jaccard benzerliği, alt-dizi kapsama) kullanan düzenli bir lojistik meta-model eğittik. \textbf{\texttt{meta\_sym}} sürümü ters-çevrilmiş satırları da eğitimine katarak HardCons'u tek başına \textbf{+2.2--2.5 puan} daha yukarı taşıdı.
\end{enumerate}

\newpage

% ==================== SECTION 4 ====================
\secbar{4.}{Doğrulanmış Artırım Tabloları ve Grafikler (\texttt{dev}, \%)}

\begin{center}
\includegraphics[width=0.99\textwidth]{figs/fig1_progression.png}
\end{center}

\subsection*{4.1 Ana İlerleme Tablosu: 4-Kulvar Ortalaması}
\begin{center}
\small
\begin{tabularx}{\textwidth}{@{}X cc cc l@{}}
\toprule
\textbf{Sistem / Aşama} & \multicolumn{2}{c}{\textbf{Kural~1 \emph{indep}}} & \multicolumn{2}{c}{\textbf{\emph{self-swap} (ilk: \emph{joint}*)}} & \textbf{Fark vs İlk \emph{indep}} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
 & F1 / Soft / Hard & OOF F1/H & F1 / Soft / Hard & Not & ($\Delta$F1 / $\Delta$Hard) \\
\midrule
İlk Rapor (\texttt{mDeBERTa-NLI} 3s) & 78.72 / 85.95 / 80.25 & -- & 78.86 / 90.27 / 82.78* & Yasak \emph{joint}* & Referans \\
v2 \texttt{encoder\_uniform} (17 ckpt, 6 aile) & 79.92 / 87.89 / 81.47 & -- & 80.26 / 90.87 / 83.39 & ZIP doğrulandı & +1.20 / +1.22 \\
v3 5-Aile Saf Encoder (\texttt{uniform}, 25 ckpt) & 81.11 / 87.77 / 81.93 & -- & 81.28 / 91.82 / 84.72 & Stage V3-1 ara & +2.39 / +1.68 \\
v3 8-Aile Encoder (\texttt{meta\_stack}, 40 ckpt) & 82.09 / 89.80 / 83.94 & 83.47 / 86.44 & 81.94 / 93.40 / 86.09 & LLM öncesi & +3.37 / +3.69 \\
v3 10-Aile (\texttt{uniform}, 50 ckpt) & 82.30 / 89.21 / 83.95 & 83.90 / 86.19 & 82.07 / 92.69 / 85.91 & Düz ortalama & +3.58 / +3.70 \\
v3 10-Aile (\texttt{oof\_nll\_blend}) & 82.12 / 89.71 / 84.04 & 83.72 / 85.84 & 81.75 / 92.69 / 85.59 & Simpleks NLL & +3.40 / +3.79 \\
v3 10-Aile (\texttt{meta\_stack}) & \textbf{82.60} / 89.94 / 84.72 & 83.69 / 86.78 & \textbf{83.03} / 94.06 / 87.73 & En yüksek F1 & \textbf{+3.88} / +4.47 \\
\textbf{v3 10-Aile (\texttt{meta\_sym})} & 82.08 / \textbf{91.95} / \textbf{86.33} & \textbf{83.25 / 87.96} & 82.91 / \textbf{96.00} / \textbf{89.11} & \textbf{OOF Kazananı} & +3.36 / \textbf{+6.08} \\
\bottomrule
\end{tabularx}
\end{center}
\noindent{\scriptsize\color{slate}\emph{Not:} 10. ailenin (\texttt{v3-enpivot-qwen-qlora}) 5 katının tamamı eklenmiştir; özellikle Track~3 (EU: 78.94$\to$\textbf{80.20} F1 \emph{ss}) ve Track~4 (Karma: 80.21$\to$\textbf{80.86} F1 \emph{ss}) belirgin sıçrama yapmıştır. \emph{meta\_sym} en yüksek küresel OOF skoruna ($\frac{1}{2}(\text{F1}+\text{Hard}) = 85.61$) sahiptir ve 4 kulvarın hepsinde tek başına OOF kazananıdır.}

\vspace{2pt}
\begin{center}
\includegraphics[width=0.91\textwidth]{figs/fig2_per_track.png}
\end{center}

\subsection*{4.2 Kulvar Bazlı Detaylı Kıyas (\texttt{İlk Rapor} $\to$ \texttt{v2} $\to$ \texttt{v3 Final 10-Aile meta\_sym}, \%)}
\begin{center}
\setlength{\tabcolsep}{3.5pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}l cccc@{}}
\toprule
\textbf{Kulvar} & \textbf{İlk Rapor (\emph{indep} / \emph{joint}*)} & \textbf{v2 (\emph{indep} / \emph{ss})} & \textbf{v3 10-Aile \texttt{meta\_sym} (\emph{indep} / \emph{ss})} & \textbf{Artış (\emph{ss} vs İlk \emph{indep})} \\
\midrule
Track 1 (EN) & 83.66/89.89/86.64 \,|\, 84.34/94.95/89.89* & 84.04/90.97/86.28 \,|\, 83.74/92.06/86.64 & \textbf{85.75/92.42/89.89} \,|\, \textbf{86.81/96.03/92.78} & +3.15 F1 / \textbf{+6.14 Hard} \\
Track 2 (ES) & 78.78/87.36/80.51 \,|\, 78.88/91.34/82.67* & 80.48/89.53/82.67 \,|\, 81.22/92.78/84.84 & \textbf{82.85/92.42/87.00} \,|\, \textbf{83.76/96.39/89.89} & +4.98 F1 / \textbf{+9.38 Hard} \\
Track 3 (EU) & 76.42/82.67/77.26 \,|\, 76.25/85.92/79.06* & 78.34/85.92/79.42 \,|\, 79.26/89.53/82.31 & \textbf{79.45/89.89/82.31} \,|\, \textbf{80.20/95.31/85.56} & +3.78 F1 / \textbf{+8.30 Hard} \\
Track 4 (Karma) & 76.02/83.87/76.59 \,|\, 75.95/88.87/79.48* & 76.82/85.14/77.50 \,|\, 76.81/89.11/79.78 & \textbf{80.26/93.08/86.10} \,|\, \textbf{80.86/96.27/88.21} & +4.84 F1 / \textbf{+11.62 Hard} \\
\bottomrule
\end{tabular}}
\end{center}
\noindent{\scriptsize\color{slate}Ham F1 tarafında \texttt{v3 meta\_stack} Track~1 \emph{ss} \textbf{86.89}, Track~2 \emph{ss} \textbf{84.31} ve Track~4 \emph{ss} \textbf{81.24} skoruna ulaşır. Tutarlı-yanlış hataların \%92--95,5'i \textsc{Eq} ile kapsama sınırındadır; ayrıca ``\emph{Saudi Women} / \emph{Saudis}'' çifti üç dilde de altın etikette ters (\textsc{Bwd}/\textsc{Fwd}) işaretlenmiş olup modeller üç dilde de doğru yönü (\textsc{Fwd}/\textsc{Bwd}) tahmin etmektedir.}

\newpage

\begin{center}
\includegraphics[width=0.98\textwidth]{figs/fig3_qwen_rescue.png}
\end{center}

\subsection*{4.3 10 Model Ailesinin Tekil Başarısı (50 / 50 Tamamlandı)}
\begin{center}
\small
\begin{tabularx}{\textwidth}{@{}>{\ttfamily\scriptsize}l l c c c c X@{}}
\toprule
\textbf{\sffamily Aile Adı} & \textbf{Tür / Kapsam} & \textbf{Durum} & \textbf{Kat} & \textbf{DEV \emph{indep}} & \textbf{DEV \emph{ss}} & \textbf{Öne Çıkan Katkı} \\
\midrule
v3-enpivot-deberta-large-nli & EN-Pivot Enc (ALL4) & \color{emerald}\textbf{OK} & 5/5 & 77.7/85.7/78.5 & 78.3/90.7/82.1 & Güçlü NLI mantığı \\
v3-enpivot-deberta-large-ts & EN-Pivot Enc (ALL4) & \color{emerald}\textbf{OK} & 5/5 & 77.9/84.5/77.4 & 77.9/89.7/80.6 & Tasksource çeşitliliği \\
v3-enpivot-roberta-large-nli & EN-Pivot Enc (ALL4) & \color{emerald}\textbf{OK} & 5/5 & 78.4/83.2/77.5 & 78.7/90.4/82.1 & En hızlı/güçlü EN-pivot enc. \\
v3-mdeberta-xnli-pooled & Çok Dilli Enc (ALL4) & \color{emerald}\textbf{OK} & 5/5 & \textbf{79.4/87.9/81.1} & \textbf{79.4/90.9/82.9} & En güçlü çok dilli kodlayıcı \\
v3-mdeberta-tasksource-pooled & Çok Dilli Enc (ALL4) & \color{emerald}\textbf{OK} & 5/5 & 77.9/86.6/80.0 & 78.1/89.8/82.0 & Geniş görev ön eğitimi \\
v3-roberta-eus-large\_track3 & Baskça Uzman (EU) & \color{emerald}\textbf{OK} & 5/5 & 73.2/81.2/71.8 & 73.0/90.3/75.8 & Doğal Baskça ortogonal çeşitlilik \\
v3-xlmr-large-xnli-pooled & Çok Dilli 560M (ALL4) & \color{emerald}\textbf{OK} & 5/5 & 78.2/87.0/79.8 & 79.1/92.9/83.8 & Çok yüksek tutarlılık \\
v3-bge-m3-pooled & Cross-Enc 568M (ALL4) & \color{emerald}\textbf{OK} & 5/5 & 77.1/86.1/77.4 & 76.9/91.2/80.6 & Arama (reranker) perspektifi \\
v3-qwen-qlora-pooled & 3B LLM Native (T1--3) & \color{emerald}\textbf{OK} & 5/5 & EN:\,\textbf{84.8}\,/\,ES:\,\textbf{82.2} & EN:\,\textbf{86.9/90.3} & Tek başına \%90.3 HardCons (EN) \\
v3-enpivot-qwen-qlora & 3B LLM EN-Pivot (ALL4) & \color{emerald}\textbf{OK} & 5/5 & \textbf{79.1/82.4/76.9} & \textbf{80.4/91.6/82.9} & \textbf{EN ss 88.0/92.4! T4 ss 79.3/81.2} \\
\bottomrule
\end{tabularx}
\end{center}
\noindent{\scriptsize\color{slate}\emph{Not:} \texttt{Latxa-8B} ve \texttt{Qwen2.5-7B} 4-bit QLoRA'da bile $\sim$9.0\,GB VRAM gerektirdiği için 8\,GB RTX~5060 sınırını aşıp otomatik atlandı; indirilen ağırlıklar \texttt{D:\textbackslash SemEval\textbackslash hf\_cache\textbackslash} altında ilerideki büyük GPU kullanımı için saklanmaktadır.}

% ==================== SECTION 5: AGENT HANDOFF ====================
\newpage
\secbar{5.}{Başka Yapay Zeka Ajanları İçin Devir (Handoff) ve Proje Haritası}

Bu bölümü başka bir yapay zeka ajanına doğrudan kopyalayıp projeyi devam ettirebilir veya açıklattırabilirsiniz:

\callout{blueacc}{bluebg}{%
  \sffamily\footnotesize
  \textbf{\color{navy}Zorunlu Kurallar ve Kısıtlar (Asla İhlal Etme):}
  \begin{itemize}[leftmargin=1.2em,itemsep=1pt,topsep=2pt]
    \item \textbf{Kural~1 (CodaBench \#18038):} Her tahmin yalnız o satırın iki ifadesine ve dillerine bağlıdır. Dosya içi eşleştirme (\texttt{joint}) gönderimde \textbf{yasaktır}. \texttt{self-swap} (satırın kendi $(a,b)$ ve $(b,a)$ çiftini puanlama) için GitHub Issue~\#3 yanıtı beklemededir; güvenli varsayılan \texttt{indep}'tir.
    \item \textbf{PhrasIS yasağı:} Harici PhrasIS verisi asla kullanılmaz. Açık Hugging Face ağırlıkları \texttt{description.txt}'de beyan edilmek şartıyla serbesttir.
    \item \textbf{Sıfır \texttt{dev} sızıntısı:} Model seçimi, ağırlıklar ve meta-stacking yalnız \texttt{train} üzerindeki 5-kat OOF tahminleriyle yapılır.
    \item \textbf{Disk kuralı:} Tüm indirilen HF modelleri, önbellekler ve checkpoint'ler \textbf{\texttt{D:\textbackslash SemEval\textbackslash}} altında tutulur (\texttt{C:}'de bırakılmaz).
    \item \textbf{Git \& yedek:} Açık onay olmadan \texttt{git commit/push} yapılmaz; \texttt{D:\textbackslash SemEval\_Backup\_v2\_20261222\textbackslash} yedeğine ve eski \texttt{v2} koşularına dokunulmaz.
  \end{itemize}
}

\subsection*{5.1 Dizin ve Depolama Envanteri (23 Aralık 2026)}
\begin{center}
\footnotesize
\begin{tabularx}{\textwidth}{@{}>{\ttfamily}l c X@{}}
\toprule
\textbf{\sffamily Yol} & \textbf{Boyut} & \textbf{İçerik ve Rol} \\
\midrule
D:\textbackslash SemEval\textbackslash hf\_cache\textbackslash & 60.32\,GB & Tüm HF taban modelleri (\texttt{HF\_HOME}); NLLB-1.3B, DeBERTa/RoBERTa, XLM-R, BGE-M3, Qwen 3B/7B, Latxa 8B \\
D:\textbackslash SemEval\textbackslash repo\textbackslash models\textbackslash & 53.55\,GB & 84 klasör: 33 adet \texttt{v2-*}, \textbf{50 adet \texttt{v3-*}}, 1 adet \texttt{mdeberta-xnli-pooled\_s1} (\texttt{bf16} safetensors + QLoRA) \\
D:\textbackslash SemEval\textbackslash repo\textbackslash results\textbackslash mt\_cache\textbackslash & $<$0.01\,GB & \texttt{nllb\_to\_en.json} (7.045 benzersiz ES/EU $\to$ EN çevirisi, \%100 kapsama) \\
D:\textbackslash SemEval\textbackslash repo\textbackslash results\textbackslash runs\textbackslash & -- & Tüm 54 eski, 58 \texttt{v2} ve \textbf{50 \texttt{v3}} koşunun \texttt{logp\_*}, \texttt{swaplogp\_*}, \texttt{scores\_v2.json}, \texttt{train\_log.json} çıktıları \\
D:\textbackslash SemEval\textbackslash repo\textbackslash src\textbackslash & -- & \texttt{train\_v3.py}, \texttt{train\_llm\_v3.py}, \texttt{mt\_pivot.py}, \texttt{run\_pipeline\_v3.py}, \texttt{stack\_and\_eval\_v3.py}, \texttt{predict\_submission\_v3.py} \\
D:\textbackslash SemEval\textbackslash tools\textbackslash tectonic\textbackslash & 0.05\,GB & Taşınabilir LaTeX derleyicisi (\texttt{tectonic.exe}) \\
D:\textbackslash SemEval\_Backup\_v2\_20261222\textbackslash & 21.37\,GB & Dokunulmamış tam v2 yedeği (34 model, ZIP'ler, PDF'ler, raporlar) \\
\bottomrule
\end{tabularx}
\end{center}
\noindent{\scriptsize\color{slate}\textbf{Boş Disk Alanı:} \texttt{D:} \textbf{1713.8\,GB} boş \quad|\quad \texttt{C:} \textbf{637.3\,GB} boş. \quad \textbf{Takvim:} Ders final raporu \textbf{28 Ara 2026}; Dev fazı sonu \textbf{9 Oca 2027}; Resmi Test fazı \textbf{10--31 Oca 2027 UTC}.}

\subsection*{5.2 Final Teslim Durumu ve Ocak 2027 Test Komutu}
\begin{enumerate}[leftmargin=1.4em,itemsep=2pt]\raggedright
  \item \textbf{Eğitim ve değerlendirme (TAMAMLANDI):} 50/50 checkpoint (\texttt{Stage V3-1}: 30/30, 674.1\,dk; \texttt{Stage V3-2}: 20/20, 195.5\,dk) ve \texttt{stack\_and\_eval\_v3.py} $\to$ \texttt{v3\_summary.json} \& \texttt{v3\_best\_system.json} üretildi.
  \item \textbf{Final ACL raporları (DERLENDİ):} \texttt{repo\textbackslash report\textbackslash build\textbackslash main.pdf} (EN) ve \texttt{main\_tr.pdf} (TR) sıfır hata ve sıfır tanımsız atıfla güncellendi.
  \item \textbf{Dev ZIP doğrulaması (ONAYLANDI):} \texttt{submission\_v3\_dev\_indep.zip} (5.933/5.940 = \textbf{\%99.88};\\
    T1 85.75/92.42/89.89, T2 82.71/92.06/86.64, T3 79.45/89.89/82.31, T4 80.27/92.90/85.98) ve\\
    \texttt{submission\_v3\_dev\_selfswap.zip} (5.931/5.940 = \textbf{\%99.85}; T1 86.81/96.03/92.78, T2 83.18/96.39/89.17,\\
    T3 80.20/95.31/85.56, T4 80.79/96.15/88.15; \texttt{description.txt} 10 HF modelini ve PhrasIS yasağını eksiksiz içerir).
  \item \textbf{Ocak 2027 test komutu:} \texttt{HF\_HOME=D:\textbackslash SemEval\textbackslash hf\_cache} ortamında \texttt{src\textbackslash predict\_submission\_v3.py --input\_dir data\textbackslash test --system\_config results\textbackslash v3\_best\_system.json --mode indep --phase final} (Issue~\#3 olumluysa \texttt{--mode selfswap}).
\end{enumerate}

\vspace{3pt}
\callout{emerald}{mintbg}{%
  \sffamily\scriptsize\textbf{\color{navy}Not:} Bu rapor \textbf{23 Aralık 2026} itibarıyla tamamlanmış \textbf{50 / 50} v3 checkpoint verisiyle üretilmiştir; tüm sayılar diskteki doğrulanmış JSON/CSV çıktılarından alınmıştır.
}

\end{document}
"""


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    BUILD_DIR.mkdir(parents=True, exist_ok=True)

    f1 = make_fig1_progression()
    f2 = make_fig2_per_track()
    f3 = make_fig3_qwen_rescue()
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
